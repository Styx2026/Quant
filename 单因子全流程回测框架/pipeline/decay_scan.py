# -*- coding: utf-8 -*-
"""衰减、半衰期和期限扫描。只使用校准窗口，不使用完整回测窗口。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.align import holding_return_panel, signal_dates_every
from pipeline.config import PipelineConfig
from pipeline.imports import decay_mod
from pipeline.schema import MarketData


def _rank_ic_mean(factor: pd.DataFrame, fwd: pd.DataFrame, dates, min_obs: int) -> dict:
    decay = decay_mod()
    ic = decay.rank_ic_series(factor.loc[dates], fwd.loc[dates], min_obs=min_obs)
    valid = ic.dropna()
    mean = float(valid.mean()) if len(valid) else np.nan
    std = float(valid.std(ddof=1)) if len(valid) > 1 else np.nan
    ir = mean / std if std and std > 0 else np.nan
    return {
        "mean_rankic": mean,
        "std_rankic": std,
        "rankicir": ir,
        "n_days": int(len(valid)),
        "series": ic,
    }


def horizon_from_half_life(half_life_k, kmax: int) -> int:
    """持仓天数由半衰期决定：四舍五入到最近的交易日，至少 1 天。"""
    if half_life_k is None or not np.isfinite(half_life_k):
        raise RuntimeError(
            f"校准窗口内 RankIC 半衰期尚未到达（kmax={kmax}），无法据此决定持仓天数。"
            "请加大 decay_kmax，或在确认半衰期后手动设置 horizon_days。"
        )
    horizon = int(np.rint(float(half_life_k)))
    return max(1, horizon)


def run_decay_and_tenor_scan(
    data: MarketData,
    alpha: pd.DataFrame,
    config: PipelineConfig,
    decay_start,
    decay_end,
    output_dir: Path,
) -> dict:
    decay = decay_mod()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 点收益衰减：用于半衰期。窗口严格限制在校准期内。
    decay_meta = decay.run_analysis(
        factor=alpha,
        returns=data.returns,
        kmax=config.decay_kmax,
        output_dir=output_dir / "decay",
        min_obs=config.min_obs,
        return_mode="point",
        show=False,
        delay=config.delay,
        start_date=decay_start,
        end_date=decay_end,
        strict_window=True,
        calendar=data.calendar,
    )

    half = decay_meta.get("half_life", {})
    half_life_k = half.get("k_half") if half.get("reached") else None

    # 先有半衰期，再决定持仓天数。期限扫描只作对照，不回头改持仓期。
    if config.horizon_days is None:
        chosen = horizon_from_half_life(half_life_k, config.decay_kmax)
        source = "half_life"
    else:
        chosen = int(config.horizon_days)
        source = "config"

    scan_horizons = list(config.horizon_candidates)
    if chosen not in scan_horizons:
        scan_horizons.append(chosen)
        scan_horizons = sorted(set(int(h) for h in scan_horizons))

    rows = []
    for horizon in scan_horizons:
        dates = signal_dates_every(
            data.calendar,
            decay_start,
            decay_end,
            every=int(horizon),
            delay=config.delay,
            horizon=int(horizon),
        )
        if len(dates) == 0:
            rows.append(
                {
                    "horizon_days": int(horizon),
                    "mean_rankic": np.nan,
                    "rankicir": np.nan,
                    "n_signals": 0,
                    "selected": int(horizon) == int(chosen),
                }
            )
            continue
        fwd = holding_return_panel(data.returns, config.delay, int(horizon))
        stats = _rank_ic_mean(alpha, fwd, dates, config.min_obs)
        rows.append(
            {
                "horizon_days": int(horizon),
                "mean_rankic": stats["mean_rankic"],
                "std_rankic": stats["std_rankic"],
                "rankicir": stats["rankicir"],
                "n_signals": stats["n_days"],
                "selected": int(horizon) == int(chosen),
            }
        )

    scan = pd.DataFrame(rows)
    scan.to_csv(output_dir / "tenor_scan.csv", index=False, encoding="utf-8-sig")

    return {
        "decay_meta": decay_meta,
        "tenor_scan": scan,
        "horizon_days": int(chosen),
        "horizon_source": source,
        "half_life_k": half_life_k,
        "decay_start": str(pd.Timestamp(decay_start).date()),
        "decay_end": str(pd.Timestamp(decay_end).date()),
    }
