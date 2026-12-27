"""
VWAP 调仓的收益归因。

尾盘归因仍使用 收益归因.py。本文件把每个交易日拆成两段：
    上午：T-1 收盘权重，收益 = VWAP / preclose - 1
    下午：T 日收盘权重，收益 = close / VWAP - 1
两段贡献相加后，仍按日输出，便于和回测净值对照。
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from 收益归因 import (  # noqa: E402
    CASH_ITEM,
    MARKET_FACTOR,
    UNEXPLAINED_ITEM,
    cash_weight,
    estimate_factor_return_one_day,
    next_trade_map,
    normalize_daily_weights,
    portfolio_specific_return,
    reconstruct_return,
    summarize_period,
    weighted_factor_exposure,
)


def _wide(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        out = out.set_index("date")
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).normalize()
    out.columns = out.columns.astype(str)
    return out


def _segment_returns(close: pd.DataFrame, preclose: pd.DataFrame, vwap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = _wide(close)
    preclose = _wide(preclose).reindex(index=close.index, columns=close.columns)
    vwap = _wide(vwap).reindex(index=close.index, columns=close.columns)
    am = vwap / preclose - 1.0
    pm = close / vwap - 1.0
    fallback = close / preclose - 1.0
    bad = ~np.isfinite(vwap) | (vwap <= 0) | ~np.isfinite(preclose) | (preclose <= 0)
    am = am.where(~bad, fallback)
    pm = pm.where(~bad, 0.0)
    return am, pm


def _weights_on(by_date: dict, date: pd.Timestamp) -> pd.DataFrame:
    return by_date[pd.Timestamp(date)]


def run_attribution_vwap(
    portfolio_weight: pd.DataFrame,
    portfolio_nav: pd.DataFrame,
    benchmark_weight: pd.DataFrame,
    benchmark_nav: pd.DataFrame,
    factor_exposure: pd.DataFrame | str | Path | Callable[[pd.Timestamp], pd.DataFrame],
    factors: Sequence[str],
    close: pd.DataFrame,
    preclose: pd.DataFrame,
    vwap: pd.DataFrame,
    cash_return: float = 0.0,
    min_obs: int = 20,
    calendar: Optional[Sequence] = None,
) -> Dict[str, pd.DataFrame]:
    p_w = normalize_daily_weights(portfolio_weight, "组合持仓")
    b_w = normalize_daily_weights(benchmark_weight, "基准持仓")
    expo = factor_exposure
    expo_dir = None
    expo_loader = factor_exposure if callable(factor_exposure) else None
    if isinstance(factor_exposure, (str, Path)):
        expo_path = Path(factor_exposure)
        if (expo_path / "exposure.parquet").is_file():
            expo = pd.read_parquet(expo_path / "exposure.parquet")
        elif expo_path.is_dir():
            expo_dir = expo_path
            expo = None
        else:
            expo = pd.read_parquet(expo_path)
    factors = list(factors)

    port_nav = portfolio_nav.copy()
    bench_nav = benchmark_nav.copy()
    port_nav["date"] = pd.to_datetime(port_nav["date"])
    bench_nav["date"] = pd.to_datetime(bench_nav["date"])
    nav = port_nav.merge(
        bench_nav[["date", "return"]].rename(columns={"return": "benchmark_return"}),
        on="date",
        how="inner",
    ).rename(columns={"return": "portfolio_return"})
    nav = nav.sort_values("date").reset_index(drop=True)
    if nav.empty:
        raise ValueError("组合收益与基准收益没有重叠日期")

    calendar_dates = sorted(pd.to_datetime(list(calendar)).unique()) if calendar is not None else sorted(nav["date"].unique())
    if len(calendar_dates) < 2:
        raise ValueError("交易日历不足两个交易日，无法做 VWAP 归因")
    lag_to_today = next_trade_map(calendar_dates)

    am_ret, pm_ret = _segment_returns(close, preclose, vwap)
    nav_by_date = nav.set_index("date")
    p_by_date = {
        pd.Timestamp(date): grp.loc[:, ["code", "weight"]].reset_index(drop=True)
        for date, grp in p_w.groupby("date", sort=False)
    }
    b_by_date = {
        pd.Timestamp(date): grp.loc[:, ["code", "weight"]].reset_index(drop=True)
        for date, grp in b_w.groupby("date", sort=False)
    }
    expo_by_date = None
    expo_dates = None
    if expo_loader is not None:
        pass
    elif expo_dir is None:
        expo = expo.copy()
        expo["date"] = pd.to_datetime(expo["date"])
        expo_by_date = {
            pd.Timestamp(date): grp.drop_duplicates("code")
            for date, grp in expo.groupby("date", sort=False)
        }
        expo_dates = set(expo_by_date)
    else:
        expo_dates = {pd.Timestamp(path.stem) for path in expo_dir.glob("*.parquet")}

    daily_rows = []
    factor_rows = []
    for lag_date, today in lag_to_today.items():
        today_ts = pd.Timestamp(today)
        lag_ts = pd.Timestamp(lag_date)
        if today_ts not in nav_by_date.index:
            continue
        if lag_ts not in p_by_date or lag_ts not in b_by_date:
            warnings.warn(f"{today_ts.date()} 缺少 T-1 持仓，已跳过", RuntimeWarning)
            continue
        if expo_dates is not None and lag_ts not in expo_dates:
            warnings.warn(f"{today_ts.date()} 缺少 T-1 暴露，已跳过", RuntimeWarning)
            continue
        if today_ts not in p_by_date or today_ts not in b_by_date:
            warnings.warn(f"{today_ts.date()} 缺少当日收盘持仓，已跳过", RuntimeWarning)
            continue

        if expo_loader is not None:
            x_lag = expo_loader(lag_ts)
            if x_lag is None or x_lag.empty:
                warnings.warn(f"{today_ts.date()} 缺少 T-1 暴露，已跳过", RuntimeWarning)
                continue
            x_lag = x_lag.drop_duplicates("code")
            x_lag["code"] = x_lag["code"].astype(str)
        elif expo_dir is None:
            x_lag = expo_by_date[lag_ts]
        else:
            x_lag = pd.read_parquet(expo_dir / f"{lag_ts.date()}.parquet").drop_duplicates("code")
            x_lag["code"] = x_lag["code"].astype(str)

        rp = float(nav_by_date.loc[today_ts, "portfolio_return"])
        rb = float(nav_by_date.loc[today_ts, "benchmark_return"])
        excess = rp - rb

        segments = (
            ("am", _weights_on(p_by_date, lag_ts), _weights_on(b_by_date, lag_ts), am_ret),
            ("pm", _weights_on(p_by_date, today_ts), _weights_on(b_by_date, today_ts), pm_ret),
        )
        factor_contrib = {fac: 0.0 for fac in factors}
        market_contrib = 0.0
        specific_contrib = 0.0
        cash_contrib = 0.0
        p_recon = 0.0
        b_recon = 0.0
        p_cov_parts = []
        b_cov_parts = []
        lag_expo = None
        segment_ok = True
        for _name, p_hold, b_hold, ret_panel in segments:
            if today_ts not in ret_panel.index:
                segment_ok = False
                break
            stock_ret = pd.to_numeric(ret_panel.loc[today_ts], errors="coerce")
            stock_ret = stock_ret[np.isfinite(stock_ret.to_numpy(dtype=float))]
            f_ret, specific, n_reg = estimate_factor_return_one_day(
                stock_ret, x_lag, factors, add_intercept=False, min_obs=min_obs
            )
            if f_ret.isna().all():
                warnings.warn(
                    f"{today_ts.date()} VWAP 分段回归样本不足（n={n_reg}），已跳过",
                    RuntimeWarning,
                )
                segment_ok = False
                break
            p_expo = weighted_factor_exposure(p_hold, x_lag, factors)
            b_expo = weighted_factor_exposure(b_hold, x_lag, factors)
            if lag_expo is None:
                lag_expo = (p_expo, b_expo)
            active_expo = {fac: float(p_expo[fac] - b_expo[fac]) for fac in factors}
            p_cash = cash_weight(p_hold)
            b_cash = cash_weight(b_hold)
            cash_contrib += (p_cash - b_cash) * cash_return
            for fac in factors:
                fac_ret = float(f_ret[fac]) if fac in f_ret.index and pd.notna(f_ret[fac]) else 0.0
                contrib = active_expo[fac] * fac_ret
                factor_contrib[fac] += contrib
                factor_rows.append(
                    {
                        "date": today_ts,
                        "lag_date": lag_ts,
                        "segment": _name,
                        "factor": fac,
                        "portfolio_exposure_lag": float(p_expo[fac]),
                        "benchmark_exposure_lag": float(b_expo[fac]),
                        "active_exposure_lag": active_expo[fac],
                        "factor_return": fac_ret,
                        "contrib": contrib,
                    }
                )
            p_spec, _ = portfolio_specific_return(p_hold, specific, stock_ret, f_ret, x_lag, factors, False)
            b_spec, _ = portfolio_specific_return(b_hold, specific, stock_ret, f_ret, x_lag, factors, False)
            specific_contrib += p_spec - b_spec
            p_seg, p_cov = reconstruct_return(p_hold, stock_ret, cash_return)
            b_seg, b_cov = reconstruct_return(b_hold, stock_ret, cash_return)
            p_recon += p_seg
            b_recon += b_seg
            p_cov_parts.append(p_cov)
            b_cov_parts.append(b_cov)

        if not segment_ok:
            continue

        attributed = float(sum(factor_contrib.values()) + cash_contrib + specific_contrib + market_contrib)
        unexplained = excess - attributed
        p_cash = cash_weight(_weights_on(p_by_date, lag_ts))
        b_cash = cash_weight(_weights_on(b_by_date, lag_ts))
        daily_rows.append(
            {
                "date": today_ts,
                "lag_date": lag_ts,
                "portfolio_return": rp,
                "benchmark_return": rb,
                "excess_return": excess,
                "portfolio_cash_weight_lag": p_cash,
                "benchmark_cash_weight_lag": b_cash,
                "portfolio_recon_return": p_recon,
                "benchmark_recon_return": b_recon,
                "portfolio_return_coverage": float(np.nanmean(p_cov_parts)) if p_cov_parts else np.nan,
                "benchmark_return_coverage": float(np.nanmean(b_cov_parts)) if b_cov_parts else np.nan,
                "specific_contrib": specific_contrib,
                "cash_contrib": cash_contrib,
                "unexplained": unexplained,
                "n_regression": np.nan,
                "used_given_factor_return": False,
                "total_asset": float(nav_by_date.loc[today_ts, "total_asset"])
                if "total_asset" in nav_by_date.columns
                else np.nan,
            }
        )
        p_lag_expo, b_lag_expo = lag_expo
        for fac, contrib in factor_contrib.items():
            factor_rows.append(
                {
                    "date": today_ts,
                    "lag_date": lag_ts,
                    "segment": "day",
                    "factor": fac,
                    "portfolio_exposure_lag": float(p_lag_expo[fac]),
                    "benchmark_exposure_lag": float(b_lag_expo[fac]),
                    "active_exposure_lag": float(p_lag_expo[fac] - b_lag_expo[fac]),
                    "factor_return": np.nan,
                    "contrib": contrib,
                }
            )

    if not daily_rows:
        raise ValueError("没有可归因的交易日。请确认 VWAP、持仓和暴露日期齐全。")

    daily = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
    factor_daily = pd.DataFrame(factor_rows)
    factor_daily = factor_daily[factor_daily["segment"] == "day"].drop(columns=["segment"])
    factor_daily = factor_daily.sort_values(["date", "factor"]).reset_index(drop=True)
    period_summary, period_detail = summarize_period(daily, factor_daily, False, factors)
    return {
        "daily_attribution": daily,
        "daily_factor_attribution": factor_daily,
        "period_attribution": period_summary,
        "period_factor_attribution": period_detail,
    }
