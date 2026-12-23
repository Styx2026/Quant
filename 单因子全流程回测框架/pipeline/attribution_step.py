# -*- coding: utf-8 -*-
"""把组合回测结果交给收益归因。权重使用每日收盘持仓，收益对齐下一交易日。

归因与风险模型使用同一套因子：国家、全部行业，以及当前可用的 CNE5 风格。
T 日因子收益和特质收益直接读取风险模型的日度结果，不再另做一套截面回归。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.cne5_styles import build_available_cne5_styles
from pipeline.config import PipelineConfig
from pipeline.imports import attribution_mod
from pipeline.risk import _cne5_exposure_on, _simple_exposure_on, excess_return_panel, prepare_daily_risk_returns
from pipeline.schema import MarketData


def _compact_weight_table(weights: pd.DataFrame) -> pd.DataFrame:
    out = weights.loc[:, ["date", "code", "weight"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["code"] = out["code"].astype(str)
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").astype("float32")
    return out


def _codes_by_date(port_w: pd.DataFrame, bench_w: pd.DataFrame) -> dict:
    codes_by_date: dict = {}
    for frame in (port_w, bench_w):
        for dt, group in frame.groupby("date", sort=False):
            key = pd.Timestamp(dt)
            codes = pd.Index(group.loc[group["code"] != "CASH", "code"].unique())
            if key in codes_by_date:
                codes_by_date[key] = codes_by_date[key].union(codes)
            else:
                codes_by_date[key] = codes
    return codes_by_date


def _risk_model_name(config: PipelineConfig) -> str:
    if config.risk_model == "cne5":
        return "cne5"
    if config.risk_model == "simple":
        return "simple"
    return config.attribution_model


def _exposure_on_day(
    data: MarketData,
    date,
    codes: pd.Index,
    model: str,
    styles,
    factor_names: list[str],
) -> pd.DataFrame:
    universe = pd.Index(data.codes.astype(str))
    if model == "cne5":
        exposure, names, industry = _cne5_exposure_on(data, date, universe, styles)
    else:
        exposure, names, industry = _simple_exposure_on(data, date, universe)
    frame = pd.DataFrame(exposure, index=universe, columns=names)
    keep_codes = pd.Index(codes.astype(str)).intersection(universe)
    industry = industry.reindex(keep_codes)
    cap = pd.to_numeric(data.market_cap.loc[date].reindex(keep_codes), errors="coerce")
    keep = industry.notna() & cap.notna() & (cap > 0)
    keep_codes = keep_codes[keep.to_numpy()]
    aligned = frame.reindex(index=keep_codes, columns=factor_names)
    finite = np.isfinite(aligned.to_numpy(dtype=float)).all(axis=1)
    keep_codes = keep_codes[finite]
    aligned = aligned.loc[keep_codes]
    out = pd.DataFrame(
        {
            "date": pd.Timestamp(date),
            "code": keep_codes,
            "market_cap": cap.loc[keep_codes].to_numpy(dtype="float32"),
        }
    )
    for name in factor_names:
        out[name] = aligned[name].to_numpy(dtype="float32")
    return out


def _build_risk_exposure_table(
    data: MarketData,
    dates,
    model: str,
    factor_names: list[str],
    codes_by_date: dict,
    min_obs: int,
) -> tuple[pd.DataFrame, dict]:
    styles = None
    meta = {"model": model, "used_styles": [], "skipped_styles": [], "notes": []}
    if model == "cne5":
        styles = build_available_cne5_styles(data, min_obs=min_obs)
        meta["used_styles"] = list(styles.used_styles)
        meta["skipped_styles"] = list(styles.skipped_styles)
        meta["notes"] = list(styles.notes)
    parts = []
    for dt in dates:
        codes_dt = pd.Index(codes_by_date.get(pd.Timestamp(dt), [])).astype(str)
        if len(codes_dt) == 0:
            continue
        out = _exposure_on_day(data, dt, codes_dt, model, styles, factor_names)
        if out.empty:
            continue
        parts.append(out)
    if not parts:
        raise RuntimeError("归因窗口内没有可用的行业和市值暴露")
    return pd.concat(parts, ignore_index=True), meta


def _ensure_cash_lag_exposure(expo: pd.DataFrame, cash_lag, factor_names: list[str]) -> pd.DataFrame:
    if cash_lag is None:
        return expo
    cash_lag = pd.Timestamp(cash_lag)
    have = set(pd.to_datetime(expo["date"])) if not expo.empty else set()
    if cash_lag in have:
        return expo
    # 首个持仓日前一交易日是现金仓，暴露表仍要留下这一天，归因才不会跳过首日。
    empty = pd.DataFrame(
        {
            "date": [cash_lag],
            "code": [""],
            "market_cap": [np.nan],
            **{name: [np.nan] for name in factor_names},
        }
    )
    return pd.concat([empty, expo], ignore_index=True)


def _factor_return_table(cache) -> pd.DataFrame:
    out = cache.factor_returns.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).normalize()
    out = out.reset_index()
    if "date" not in out.columns:
        out = out.rename(columns={out.columns[0]: "date"})
    return out


def run_attribution_step(
    data: MarketData,
    portfolio: dict,
    output_dir: Path,
    config: PipelineConfig | None = None,
) -> dict:
    config = config or PipelineConfig()
    attr = attribution_mod()
    nav = portfolio["portfolio_nav"].copy()
    nav["date"] = pd.to_datetime(nav["date"])
    dates = pd.DatetimeIndex(nav["date"]).unique().sort_values()
    first_hold = pd.Timestamp(dates.min())
    prev_dates = data.calendar[data.calendar < first_hold]
    cash_lag = pd.Timestamp(prev_dates[-1]) if len(prev_dates) else None
    # 首个持仓日前一交易日记为现金仓，用来分解首日建仓成本和当日超额。
    attr_calendar = data.calendar[data.calendar >= (cash_lag if cash_lag is not None else first_hold)]
    port_w = _compact_weight_table(portfolio["portfolio_weight"])
    bench_w = _compact_weight_table(portfolio["benchmark_weight"])
    if cash_lag is not None:
        cash_row = pd.DataFrame({"date": [cash_lag, cash_lag], "code": ["CASH", "CASH"], "weight": [1.0, 1.0]})
        port_w = pd.concat([cash_row.iloc[[0]], port_w], ignore_index=True)
        bench_w = pd.concat([cash_row.iloc[[1]], bench_w], ignore_index=True)
        dates = pd.DatetimeIndex([cash_lag]).append(dates)
    codes_by_date = _codes_by_date(port_w, bench_w)
    model = _risk_model_name(config)
    cache = prepare_daily_risk_returns(data, config, model=model)
    stock_ret = excess_return_panel(data).reindex(index=dates).astype("float32")

    if cache is None:
        raise RuntimeError("收益归因需要风险模型的日度因子收益和特质收益")

    factors = [str(col) for col in cache.factor_returns.columns]
    expo, meta = _build_risk_exposure_table(
        data, dates, model, factors, codes_by_date, config.min_obs
    )
    expo = _ensure_cash_lag_exposure(expo, cash_lag, factors)

    result = attr.run_attribution(
        portfolio_weight=port_w,
        portfolio_nav=portfolio["portfolio_nav"],
        benchmark_weight=bench_w,
        benchmark_nav=portfolio["benchmark_nav"],
        factor_exposure=expo,
        factors=factors,
        stock_return=stock_ret,
        factor_return=_factor_return_table(cache),
        specific_return=cache.specific_returns,
        add_intercept=False,
        cash_return=0.0,
        min_obs=max(10, len(factors) + 3),
        calendar=attr_calendar,
    )
    out = output_dir / "attribution"
    attr.save_outputs(result, str(out))
    result["style_meta"] = meta
    pd.Series(
        {
            "model": meta.get("model"),
            "used_styles": ",".join(meta.get("used_styles", [])),
            "skipped_styles": ",".join(meta.get("skipped_styles", [])),
        }
    ).to_csv(out / "归因因子开关.csv", encoding="utf-8-sig", header=["value"])
    return result
