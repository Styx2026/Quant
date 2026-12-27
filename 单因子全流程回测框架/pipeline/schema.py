# -*- coding: utf-8 -*-
"""全流程统一输入。

所有行情、因子、分类都使用同一种宽表：
    index  = 交易日 DatetimeIndex
    columns = 股票代码字符串

行业可以是静态 Series（index=股票）或时变宽表（日期 x 股票）。
行业权重可以是静态 Series（index=行业）或时变宽表（日期 x 行业）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Union

import pandas as pd


Panel = pd.DataFrame
IndustryLike = Union[pd.Series, pd.DataFrame]


@dataclass
class MarketData:
    calendar: pd.DatetimeIndex
    close: Panel
    returns: Panel
    alpha: Panel
    market_cap: Panel
    industry: IndustryLike
    industry_weights: IndustryLike
    turnover: Optional[Panel] = None
    volume: Optional[Panel] = None
    shares_outstanding: Optional[Panel] = None
    volatility: Optional[Panel] = None
    limit_status: Optional[Panel] = None
    suspended: Optional[Panel] = None
    preclose: Optional[Panel] = None
    vwap: Optional[Panel] = None
    limit_status_allday: Optional[Panel] = None
    benchmark_weight: Optional[Panel] = None
    # 官方指数收盘价，仅作对照。组合绩效和超额使用含分红的成分股基准收益。
    benchmark_close: Optional[pd.Series] = None
    benchmark_return: Optional[pd.Series] = None
    existing_factors: Dict[str, Panel] = field(default_factory=dict)
    risk_free: Optional[pd.Series] = None
    listing_days: Optional[Panel] = None
    is_st: Optional[Panel] = None
    fundamental_descriptors: Optional[dict] = None
    # 若已经算好风险模型，可直接传入，键与优化器一致。
    provided_risk: Optional[dict] = None
    # 预计算的可获取 CNE5 风格宽表。有则直接使用，避免全市场重复计算。
    cne5_styles: Optional[dict] = None
    # 日度因子收益和特质收益的磁盘缓存目录。
    risk_cache_dir: Optional[str] = None
    codes: Optional[pd.Index] = None
