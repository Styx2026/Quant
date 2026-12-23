# -*- coding: utf-8 -*-
"""单因子构造：在已有原始 alpha 上做截面去极值、中性化和标准化。"""

from __future__ import annotations

import pandas as pd

from pipeline.align import industry_on
from pipeline.config import PipelineConfig
from pipeline.imports import zscore_mod
from pipeline.schema import MarketData


def panel_to_long(panel: pd.DataFrame, value_name: str) -> pd.DataFrame:
    stacked = panel.stack(future_stack=True).rename(value_name).reset_index()
    stacked.columns = ["date", "code", value_name]
    stacked["code"] = stacked["code"].astype(str)
    stacked[value_name] = pd.to_numeric(stacked[value_name], errors="coerce")
    return stacked.dropna(subset=[value_name])


def construct_alpha(data: MarketData, config: PipelineConfig) -> pd.DataFrame:
    """输入已经初步计算的原始 alpha 宽表，输出同形状的标准化因子。"""
    zscore = zscore_mod()
    pieces = []
    dates = []
    for date in data.calendar:
        if date not in data.alpha.index:
            continue
        raw = pd.to_numeric(data.alpha.loc[date], errors="coerce")
        if raw.notna().sum() == 0:
            continue
        industry = industry_on(data.industry, date)
        cap = pd.to_numeric(data.market_cap.loc[date], errors="coerce")
        frame = pd.DataFrame(
            {
                "行业": industry.reindex(raw.index).to_numpy(),
                "市值": cap.reindex(raw.index).to_numpy(),
                "alpha": raw.to_numpy(),
            },
            index=raw.index.astype(str),
        )
        processed = zscore.process_cross_section(
            frame,
            factor_cols=["alpha"],
            industry_col="行业",
            mktcap_col="市值",
            fill_missing=config.fill_missing,
            n_mad=config.n_mad,
        )
        pieces.append(processed["alpha"].rename(date))
        dates.append(date)
    if not pieces:
        raise ValueError("原始 alpha 在交易日历上全部缺失，无法构造因子")
    wide = pd.DataFrame(pieces)
    wide.index = pd.DatetimeIndex(dates).normalize()
    wide.columns = wide.columns.astype(str)
    return wide.reindex(index=data.calendar, columns=data.codes).astype("float32")
