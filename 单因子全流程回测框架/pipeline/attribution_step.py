# -*- coding: utf-8 -*-
"""把组合回测结果交给收益归因。权重使用每日收盘持仓，收益对齐下一交易日。

归因与风险模型使用同一套因子：国家、全部行业，以及当前可用的 CNE5 风格。
T 日因子收益和特质收益直接读取风险模型的日度结果，不再另做一套截面回归。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.align import industry_on
from pipeline.cne5_styles import build_available_cne5_styles
from pipeline.config import PipelineConfig
from pipeline.imports import attribution_mod, attribution_vwap_mod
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


def _factor_groups(factor_names: list[str]) -> tuple[list[str], list[str]]:
    industry_names = [name[4:] for name in factor_names if str(name).startswith("ind_")]
    style_names = [name for name in factor_names if name != "country" and not str(name).startswith("ind_")]
    return industry_names, style_names


def _saved_cne5_exposure_on_day(
    data: MarketData,
    date,
    codes: pd.Index,
    styles,
    factor_names: list[str],
) -> pd.DataFrame:
    """直接读取已保存的行业和 CNE5 风格暴露，拼出归因用的因子暴露。"""
    empty = pd.DataFrame(columns=["date", "code", "market_cap", *factor_names])
    universe = pd.Index(data.codes.astype(str))
    keep_codes = pd.Index(codes.astype(str)).intersection(universe)
    if len(keep_codes) == 0 or date not in data.market_cap.index:
        return empty
    industry_names, style_names = _factor_groups(factor_names)
    industry = industry_on(data.industry, date).reindex(keep_codes)
    cap = pd.to_numeric(data.market_cap.loc[date].reindex(keep_codes), errors="coerce")
    style_cols = []
    for name in style_names:
        panel = styles.panels.get(name)
        if panel is None or date not in panel.index:
            style_cols.append(np.full(len(keep_codes), np.nan))
        else:
            style_cols.append(pd.to_numeric(panel.loc[date].reindex(keep_codes), errors="coerce").to_numpy(dtype=float))
    style_mat = np.column_stack(style_cols) if style_cols else np.zeros((len(keep_codes), 0), dtype=float)
    name_to_i = {name: i for i, name in enumerate(industry_names)}
    mapped = industry.astype(str).map(name_to_i)
    selected = (
        industry.notna().to_numpy()
        & mapped.notna().to_numpy()
        & cap.notna().to_numpy()
        & (cap.to_numpy(dtype=float) > 0)
        & (np.isfinite(style_mat).all(axis=1) if style_mat.size else np.ones(len(keep_codes), dtype=bool))
    )
    if not selected.any():
        return empty
    kept = keep_codes[selected]
    n_keep = int(selected.sum())
    out = pd.DataFrame(
        {
            "date": pd.Timestamp(date),
            "code": kept.astype(str),
            "market_cap": cap.to_numpy(dtype="float32")[selected],
            "country": np.ones(n_keep, dtype="float32"),
        }
    )
    industry_mat = np.zeros((n_keep, len(industry_names)), dtype="float32")
    if industry_names:
        industry_mat[np.arange(n_keep), mapped.to_numpy()[selected].astype(int)] = 1.0
    for i, name in enumerate(industry_names):
        out[f"ind_{name}"] = industry_mat[:, i]
    for i, name in enumerate(style_names):
        out[name] = style_mat[selected, i].astype("float32")
    return out.loc[:, ["date", "code", "market_cap", *factor_names]]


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


def _write_risk_exposure_dir(
    data: MarketData,
    dates,
    output_dir: Path,
    model: str,
    factor_names: list[str],
    codes_by_date: dict,
    min_obs: int,
) -> tuple[Path, dict]:
    styles = None
    meta = {"model": model, "used_styles": [], "skipped_styles": [], "notes": []}
    use_saved_cne5 = False
    if model == "cne5":
        styles = build_available_cne5_styles(data, min_obs=min_obs)
        meta["used_styles"] = list(styles.used_styles)
        meta["skipped_styles"] = list(styles.skipped_styles)
        meta["notes"] = list(styles.notes)
        use_saved_cne5 = bool(styles.used_styles)
        if data.cne5_styles:
            meta["notes"] = list(meta["notes"]) + ["归因暴露直接读取 data/cne5 和行业分类"]
    expo_dir = Path(output_dir) / "attribution" / "_expo"
    expo_dir.mkdir(parents=True, exist_ok=True)
    pieces = []
    for dt in dates:
        codes_dt = pd.Index(codes_by_date.get(pd.Timestamp(dt), [])).astype(str)
        if len(codes_dt) == 0:
            continue
        if use_saved_cne5:
            out = _saved_cne5_exposure_on_day(data, dt, codes_dt, styles, factor_names)
        else:
            out = _exposure_on_day(data, dt, codes_dt, model, styles, factor_names)
        if out.empty:
            continue
        pieces.append(out)
    if not pieces:
        raise RuntimeError("归因窗口内没有可用的行业和市值暴露")
    exposure = pd.concat(pieces, ignore_index=True)
    exposure_path = expo_dir / "exposure.parquet"
    exposure.to_parquet(exposure_path, index=False)
    for old in expo_dir.glob("*.parquet"):
        if old.name != "exposure.parquet":
            old.unlink()
    return exposure, meta


def _ensure_cash_lag_exposure(exposure: pd.DataFrame, cash_lag, factor_names: list[str]) -> pd.DataFrame:
    if cash_lag is None:
        return exposure
    cash_lag = pd.Timestamp(cash_lag)
    have = pd.to_datetime(exposure["date"])
    if bool((have == cash_lag).any()):
        return exposure
    placeholder = pd.DataFrame(
        {
            "date": [cash_lag],
            "code": ["__cash_lag__"],
            "market_cap": [np.nan],
        }
    )
    for name in factor_names:
        placeholder[name] = np.nan
    return pd.concat([placeholder, exposure], ignore_index=True)


def _reuse_risk_expo(output_dir: Path, dates, factor_names: list[str]) -> pd.DataFrame | None:
    expo_dir = Path(output_dir) / "attribution" / "_expo"
    exposure_path = expo_dir / "exposure.parquet"
    need = {pd.Timestamp(dt).normalize() for dt in dates}
    if exposure_path.is_file():
        exposure = pd.read_parquet(exposure_path)
        if "country" not in exposure.columns or any(name not in exposure.columns for name in factor_names):
            return None
        have = set(pd.to_datetime(exposure["date"]).dt.normalize())
        if not need.issubset(have):
            return None
        return exposure
    if not expo_dir.is_dir():
        return None
    daily_files = [path for path in expo_dir.glob("*.parquet") if path.stem != "exposure"]
    have = {path.stem for path in daily_files}
    need_text = {pd.Timestamp(dt).strftime("%Y-%m-%d") for dt in dates}
    if not need_text.issubset(have):
        return None
    sample = pd.read_parquet(expo_dir / f"{pd.Timestamp(dates[-1]).date()}.parquet")
    if "country" not in sample.columns:
        return None
    if any(name not in sample.columns for name in factor_names):
        return None
    pieces = [pd.read_parquet(path) for path in sorted(daily_files)]
    return pd.concat(pieces, ignore_index=True)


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
    portfolio["portfolio_weight"] = None
    bench_w = _compact_weight_table(portfolio["benchmark_weight"])
    portfolio["benchmark_weight"] = None
    portfolio["eod_weights"] = None
    import gc

    gc.collect()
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
    expo = None
    meta = None
    if str(config.rebalance_mode) != "vwap":
        reused = _reuse_risk_expo(output_dir, dates, factors)
        if reused is None:
            expo, meta = _write_risk_exposure_dir(
                data, dates, output_dir, model, factors, codes_by_date, config.min_obs
            )
        else:
            expo = reused
            styles = build_available_cne5_styles(data, min_obs=config.min_obs) if model == "cne5" else None
            meta = {
                "model": model,
                "used_styles": list(styles.used_styles) if styles is not None else [],
                "skipped_styles": list(styles.skipped_styles) if styles is not None else [],
                "notes": ["复用已保存的日度暴露"],
            }
        expo = _ensure_cash_lag_exposure(expo, cash_lag, factors)

    if str(config.rebalance_mode) == "vwap":
        if data.vwap is None:
            raise RuntimeError("VWAP 归因需要 vwap")
        preclose = data.preclose
        if preclose is None:
            preclose = data.close.shift(1)
            preclose.iloc[0] = data.close.iloc[0]
        styles = build_available_cne5_styles(data, min_obs=config.min_obs) if model == "cne5" else None
        use_saved_cne5 = bool(styles is not None and styles.used_styles)
        universe = pd.Index(data.codes.astype(str))
        expo_cache: dict = {}

        def _load_full_exposure(date):
            key = pd.Timestamp(date)
            if key not in expo_cache:
                if use_saved_cne5:
                    expo_cache[key] = _saved_cne5_exposure_on_day(data, key, universe, styles, factors)
                else:
                    expo_cache[key] = _exposure_on_day(data, key, universe, model, styles, factors)
            return expo_cache[key]

        attr_vwap = attribution_vwap_mod()
        result = attr_vwap.run_attribution_vwap(
            portfolio_weight=port_w,
            portfolio_nav=portfolio["portfolio_nav"],
            benchmark_weight=bench_w,
            benchmark_nav=portfolio["benchmark_nav"],
            factor_exposure=_load_full_exposure,
            factors=factors,
            close=data.close,
            preclose=preclose,
            vwap=data.vwap,
            cash_return=0.0,
            min_obs=max(10, len(factors) + 3),
            calendar=attr_calendar,
        )
        meta = {
            "model": model,
            "used_styles": list(styles.used_styles) if styles is not None else [],
            "skipped_styles": list(styles.skipped_styles) if styles is not None else [],
            "notes": ["VWAP 归因按上午、下午分段重估因子收益"],
        }
    else:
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
