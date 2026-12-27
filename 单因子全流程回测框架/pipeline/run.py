# -*- coding: utf-8 -*-
"""全流程编排。

顺序：
1. 对齐交易日历与股票代码
2. 单因子构造（原始 alpha 已给定）
3. 在校准窗口做衰减、半衰期和期限扫描
4. 在回测窗口做单因子检验
5. 相关性和增量信息检验
6. 带约束和成本的组合回测
7. 收益归因
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.align import (
    align_market_data,
    default_sample_split,
    ic_forward_return_panel,
    signal_dates_every,
)
from pipeline.attribution_step import run_attribution_step
from pipeline.config import PipelineConfig
from pipeline.construct import construct_alpha
from pipeline.decay_scan import run_decay_and_tenor_scan
from pipeline.evaluate import run_incremental_test, run_single_factor_test
from pipeline.portfolio import run_constrained_backtest
from pipeline.result import PipelineResult
from pipeline.schema import MarketData


def _resolve_windows(calendar: pd.DatetimeIndex, config: PipelineConfig):
    if config.decay_start and config.decay_end and config.backtest_start and config.backtest_end:
        decay_start = pd.Timestamp(config.decay_start).normalize()
        decay_end = pd.Timestamp(config.decay_end).normalize()
        backtest_start = pd.Timestamp(config.backtest_start).normalize()
        backtest_end = pd.Timestamp(config.backtest_end).normalize()
    else:
        decay_start, decay_end, backtest_start, backtest_end = default_sample_split(
            calendar, config.decay_frac
        )
        if config.decay_start:
            decay_start = pd.Timestamp(config.decay_start).normalize()
        if config.decay_end:
            decay_end = pd.Timestamp(config.decay_end).normalize()
        if config.backtest_start:
            backtest_start = pd.Timestamp(config.backtest_start).normalize()
        if config.backtest_end:
            backtest_end = pd.Timestamp(config.backtest_end).normalize()

    if decay_start > decay_end or backtest_start > backtest_end:
        raise ValueError("样本窗口起止日期颠倒")
    same = (
        pd.Timestamp(decay_start) == pd.Timestamp(backtest_start)
        and pd.Timestamp(decay_end) == pd.Timestamp(backtest_end)
    )
    if same:
        raise ValueError("半衰期 / 期限扫描窗口不能等于完整回测窗口，请分开设置 decay_* 与 backtest_*")
    return decay_start, decay_end, backtest_start, backtest_end


def _calibration_ic(data: MarketData, alpha: pd.DataFrame, config: PipelineConfig, horizon: int, start, end) -> float:
    dates = signal_dates_every(
        data.calendar, start, end, every=config.signal_every or horizon, delay=config.delay, horizon=horizon
    )
    fwd = ic_forward_return_panel(data, config, horizon)
    ics = []
    for dt in dates:
        pair = pd.concat([alpha.loc[dt], fwd.loc[dt]], axis=1, keys=["x", "y"]).dropna()
        if len(pair) < config.min_obs:
            continue
        ics.append(float(pair["x"].corr(pair["y"], method="pearson")))
    if not ics:
        return 0.0
    return float(np.nanmean(ics))


def run_pipeline(data: MarketData, config: PipelineConfig | None = None) -> PipelineResult:
    config = config or PipelineConfig()
    config.validate()
    data = align_market_data(data)
    decay_start, decay_end, backtest_start, backtest_end = _resolve_windows(data.calendar, config)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("构造标准化因子", flush=True)
    alpha = construct_alpha(data, config)
    alpha_out = alpha.copy()
    alpha_out.insert(0, "date", pd.to_datetime(alpha_out.index).strftime("%Y-%m-%d"))
    alpha_out.to_parquet(output_dir / "alpha_constructed.parquet", index=False)

    print("计算半衰期并扫描持仓期限", flush=True)
    scan = run_decay_and_tenor_scan(
        data, alpha, config, decay_start, decay_end, output_dir
    )
    horizon = int(scan["horizon_days"])
    print(f"持仓期 {horizon} 个交易日", flush=True)

    print("单因子检验", flush=True)
    single, signals = run_single_factor_test(
        data, alpha, config, horizon, backtest_start, backtest_end, output_dir
    )
    print("增量信息检验", flush=True)
    incremental = run_incremental_test(
        data, alpha, config, horizon, backtest_start, backtest_end, output_dir
    )

    ic = _calibration_ic(data, alpha, config, horizon, decay_start, decay_end)
    # 组合得分在 higher_better=False 时已经取反，IC 也改成与得分同向
    if not config.higher_better:
        ic = -ic
    print(
        f"校准窗口 IC {ic:.6f}；滚动 IC 回看 {config.ic_lookback_days} 个交易日，窗口内尚无已完成信号期时使用该 IC",
        flush=True,
    )
    print("组合回测", flush=True)
    portfolio = run_constrained_backtest(
        data,
        alpha,
        config,
        horizon,
        information_coefficient=ic,
        backtest_start=backtest_start,
        backtest_end=backtest_end,
        output_dir=output_dir,
    )
    print("收益归因", flush=True)
    attribution = run_attribution_step(data, portfolio, output_dir, config)

    summary = {
        "delay": config.delay,
        "horizon_days": horizon,
        "horizon_source": scan.get("horizon_source", "config" if config.horizon_days is not None else "half_life"),
        "decay_start": str(pd.Timestamp(decay_start).date()),
        "decay_end": str(pd.Timestamp(decay_end).date()),
        "backtest_start": str(pd.Timestamp(backtest_start).date()),
        "backtest_end": str(pd.Timestamp(backtest_end).date()),
        "half_life_k": scan.get("half_life_k"),
        "calibration_ic": ic,
        "single_factor_rankic": float(single.table1.loc["全市场", "RankIC"]),
        "n_backtest_signals": int(len(signals)),
        "portfolio_end_assets": portfolio["end_assets"],
        "n_rebalance": portfolio["n_rebalance"],
        "portfolio_performance": portfolio["performance"].iloc[0].to_dict(),
        "incremental": incremental.get("summary") if not incremental.get("skipped") else incremental,
        "risk_model": config.risk_model,
        "incremental_baseline": incremental.get("baseline_source"),
        "attribution_model": (attribution.get("style_meta") or {}).get("model", config.attribution_model),
        "attribution_styles": (attribution.get("style_meta") or {}).get("used_styles"),
        "attribution_excess": None,
    }
    period = attribution["period_attribution"]
    lookup = {row.item: row.value for row in period.itertuples(index=False)}
    summary["attribution_excess"] = lookup.get("excess_cum_return")
    summary["attribution_link_gap"] = lookup.get("link_gap")

    (output_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    scan["tenor_scan"].to_csv(output_dir / "tenor_scan.csv", index=False, encoding="utf-8-sig")
    return PipelineResult.from_mapping(
        {
            "config": config,
            "data": data,
            "alpha": alpha,
            "scan": scan,
            "single_factor": single,
            "incremental": incremental,
            "portfolio": portfolio,
            "attribution": attribution,
            "summary": summary,
        },
        output_dir=output_dir,
    )
