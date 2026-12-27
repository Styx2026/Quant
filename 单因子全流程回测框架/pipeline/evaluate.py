# -*- coding: utf-8 -*-
"""单因子检验，以及相关性和增量信息检验。"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.align import holding_return_panel, signal_dates_every
from pipeline.cne5_styles import resolve_incremental_factors
from pipeline.config import PipelineConfig
from pipeline.construct import panel_to_long
from pipeline.imports import factor_test_mod, incremental_mod
from pipeline.schema import MarketData


def run_single_factor_test(
    data: MarketData,
    alpha: pd.DataFrame,
    config: PipelineConfig,
    horizon_days: int,
    backtest_start,
    backtest_end,
    output_dir: Path,
):
    ft = factor_test_mod()
    signals = signal_dates_every(
        data.calendar,
        backtest_start,
        backtest_end,
        every=config.signal_every or horizon_days,
        delay=config.delay,
        horizon=horizon_days,
    )
    if len(signals) == 0:
        raise RuntimeError("回测窗口内没有可用信号日")

    tester = ft.FactorTester(
        alpha=alpha,
        returns=data.returns,
        market_cap=data.market_cap,
        industry=data.industry,
        industry_weights=data.industry_weights,
        delay=config.delay,
        horizon_days=horizon_days,
        signal_dates=signals,
        n_groups=config.n_groups,
        higher_better=config.higher_better,
        rf=config.rf,
        calendar=data.calendar,
    )
    result = tester.run()
    ft.save_results(result, output_dir / "single_factor")
    return result, signals


def _panel_rank_ic(factor: pd.DataFrame, fwd: pd.DataFrame, dates, min_obs: int) -> pd.Series:
    values = []
    index = []
    for dt in dates:
        x = factor.loc[dt]
        y = fwd.loc[dt]
        pair = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
        index.append(dt)
        if len(pair) < min_obs or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
            values.append(np.nan)
        else:
            values.append(float(pair["x"].corr(pair["y"], method="spearman")))
    return pd.Series(values, index=pd.DatetimeIndex(index), name="rankic")


def run_incremental_test(
    data: MarketData,
    alpha: pd.DataFrame,
    config: PipelineConfig,
    horizon_days: int,
    backtest_start,
    backtest_end,
    output_dir: Path,
) -> dict:
    baseline_factors, baseline_source = resolve_incremental_factors(
        data,
        existing_factor_names=config.existing_factor_names,
        baseline=config.incremental_baseline,
    )
    if not baseline_factors:
        return {"skipped": True, "reason": "没有已有因子，也无法构造 CNE5 风格因子"}

    inc = incremental_mod()
    names = list(baseline_factors)

    window = data.calendar[(data.calendar >= pd.Timestamp(backtest_start)) & (data.calendar <= pd.Timestamp(backtest_end))]
    daily_parts = []
    residual_wide_parts = []
    regression_parts = []
    out = output_dir / "incremental"
    out.mkdir(parents=True, exist_ok=True)
    residual_csv = out / "多重线性回归残差.csv"
    # 全样本一次展开会到千万行，按年合并，避免增量检验把内存打满
    for i, year in enumerate(sorted(set(window.year))):
        year_dates = window[window.year == year]
        merged = panel_to_long(alpha.loc[year_dates], "new_alpha")
        for name in names:
            merged = merged.merge(
                panel_to_long(baseline_factors[name].loc[year_dates], name),
                on=["date", "code"],
                how="left",
            )
        panel = inc.prepare_panel(merged, "date", "code", "new_alpha", names)
        _, rank_ic_daily = inc.compute_rank_ic_tables(panel, "date", "new_alpha", names, config.min_obs)
        residuals, regression_summary = inc.compute_cross_section_residuals(
            panel=panel,
            date_col="date",
            code_col="code",
            new_factor="new_alpha",
            old_factors=names,
            min_obs=config.min_obs,
            standardize=True,
            rank_regress=False,
        )
        daily_parts.append(rank_ic_daily)
        residual_wide_parts.append(residuals.pivot(index="date", columns="code", values="residual"))
        regression_parts.append(regression_summary)
        residuals.to_csv(
            residual_csv,
            index=False,
            encoding="utf-8-sig",
            mode="w" if i == 0 else "a",
            header=i == 0,
        )
        del merged, panel, residuals, regression_summary, rank_ic_daily
        gc.collect()

    rank_ic_daily = pd.concat(daily_parts, ignore_index=True)
    regression_summary = pd.concat(regression_parts, ignore_index=True)
    summary_rows = []
    for old_factor in names:
        series = rank_ic_daily[old_factor].dropna()
        n_obs_series = rank_ic_daily.loc[rank_ic_daily[old_factor].notna(), f"n_obs_{old_factor}"]
        mean_rank_ic = float(series.mean()) if not series.empty else np.nan
        std_rank_ic = float(series.std(ddof=1)) if len(series) > 1 else np.nan
        summary_rows.append(
            {
                "new_factor": "new_alpha",
                "old_factor": old_factor,
                "mean_rank_ic": mean_rank_ic,
                "abs_mean_rank_ic": abs(mean_rank_ic) if pd.notna(mean_rank_ic) else np.nan,
                "rank_ic_std": std_rank_ic,
                "rank_ic_ir": (mean_rank_ic / std_rank_ic) if std_rank_ic and std_rank_ic > 0 else np.nan,
                "positive_ratio": float((series > 0).mean()) if not series.empty else np.nan,
                "mean_n_obs": float(n_obs_series.mean()) if not n_obs_series.empty else np.nan,
                "n_dates": int(series.shape[0]),
            }
        )
    rank_ic_summary = pd.DataFrame(summary_rows)

    rank_ic_summary.to_csv(out / "表1_新因子与组合已有因子RankIC.csv", index=False, encoding="utf-8-sig")
    rank_ic_daily.to_csv(out / "截面RankIC明细.csv", index=False, encoding="utf-8-sig")
    regression_summary.to_csv(out / "截面回归摘要.csv", index=False, encoding="utf-8-sig")

    residual_wide = pd.concat(residual_wide_parts).sort_index()
    residual_wide.index = pd.DatetimeIndex(pd.to_datetime(residual_wide.index)).normalize()
    residual_wide = residual_wide.reindex(index=data.calendar, columns=data.codes)
    del residual_wide_parts
    gc.collect()

    signals = signal_dates_every(
        data.calendar,
        backtest_start,
        backtest_end,
        every=config.signal_every or horizon_days,
        delay=config.delay,
        horizon=horizon_days,
    )
    fwd = holding_return_panel(data.returns, config.delay, horizon_days)
    raw_ic = _panel_rank_ic(alpha, fwd, signals, config.min_obs)
    resid_ic = _panel_rank_ic(residual_wide, fwd, signals, config.min_obs)
    ic_table = pd.DataFrame(
        {
            "raw_rankic": raw_ic,
            "residual_rankic": resid_ic,
        }
    )
    ic_table.to_csv(out / "残差持有期RankIC.csv", encoding="utf-8-sig")
    summary = {
        "skipped": False,
        "baseline_source": baseline_source,
        "baseline_factors": names,
        "mean_raw_rankic": float(raw_ic.mean()),
        "mean_residual_rankic": float(resid_ic.mean()),
        "residual_rankicir": float(resid_ic.mean() / resid_ic.std(ddof=1))
        if resid_ic.dropna().shape[0] > 1 and resid_ic.std(ddof=1) > 0
        else np.nan,
        "mean_r2": float(regression_summary.loc[~regression_summary["skipped"], "r_squared"].mean())
        if (~regression_summary["skipped"]).any()
        else np.nan,
    }
    pd.Series(summary).to_csv(out / "增量信息摘要.csv", encoding="utf-8-sig", header=["value"])
    return {
        "skipped": False,
        "baseline_source": baseline_source,
        "baseline_factors": names,
        "rank_ic_summary": rank_ic_summary,
        "residuals": residual_wide,
        "summary": summary,
        "regression_summary": regression_summary,
    }
