# -*- coding: utf-8 -*-
"""全流程统一参数。

持仓期、delay、交易日历和样本切分都只在这里定义，各子程序从同一份配置读取。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union


@dataclass
class PipelineConfig:
    # 信号日 T 之后 delay 个交易日收盘成交；delay=1 表示下一交易日收盘成交。
    delay: int = 1
    # 持仓交易日数。None 表示先在校准窗口计算 RankIC 半衰期，再取整作为持仓天数。
    horizon_days: Optional[int] = None
    horizon_candidates: Tuple[int, ...] = (5, 10, 20, 40)
    decay_kmax: int = 40
    # 半衰期 / 期限扫描窗口。必须与回测窗口不是同一段。
    decay_start: Optional[str] = None
    decay_end: Optional[str] = None
    # 单因子检验、增量 IC、组合回测、归因窗口。
    backtest_start: Optional[str] = None
    backtest_end: Optional[str] = None
    # 未指定窗口时，按交易日把样本切成前 decay_frac 做校准，其余做回测。
    decay_frac: float = 0.40
    # 信号间隔（交易日）。None 表示等于最终持仓期，避免持仓重叠。
    signal_every: Optional[int] = None
    # 优化器滚动 IC 的回看交易日数。历史不足时，从现有最早日期取到当前信号日。
    ic_lookback_days: int = 504
    n_groups: int = 10
    higher_better: bool = True
    min_obs: int = 8
    fill_missing: bool = False
    n_mad: float = 5.0
    rf: float = 0.0
    initial_assets: float = 100_000_000.0
    slippage: float = 0.0005
    impact_coef: float = 1.0
    tracking_error_limit: float = 0.06
    stock_deviation: float = 0.02
    industry_deviation: float = 0.03
    constituent_share_min: float = 0.80
    vol_lookback: int = 20
    amount_lookback: int = 20
    risk_model: str = "cne5"  # simple | cne5 | provided
    risk_lookback: int = 60  # 保留兼容；调仓日风险改由 USE4 使用截至当日的全部有效因子收益
    # 日度因子收益和特质收益的缓存目录。None 时，若数据目录带了 risk_cache 就用那里。
    risk_cache_dir: Optional[str] = None
    # True 时只读取已有风险缓存。缓存缺失或指纹不一致就停止，不重新计算，也不覆盖。
    risk_cache_readonly: bool = False
    # auto: 有已有因子就用已有因子，否则用可获取的 CNE5 风格因子
    incremental_baseline: str = "auto"  # auto | existing | cne5
    attribution_model: str = "cne5"  # cne5 | simple
    # close: 尾盘调仓，优化器 IC 用收盘持有期收益。
    # vwap: 全天 VWAP 调仓，优化器 IC 用 VWAP 持有期收益。
    rebalance_mode: str = "close"
    # VWAP 调仓时，单只股票当日成交不超过该比例乘以当日成交量或成交额。
    vwap_participation: float = 0.10
    output_dir: str = "output/pipeline"
    existing_factor_names: Sequence[str] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.delay < 0:
            raise ValueError("delay 必须 >= 0")
        if self.horizon_days is not None and self.horizon_days < 1:
            raise ValueError("horizon_days 必须为正整数")
        if not self.horizon_candidates:
            raise ValueError("horizon_candidates 不能为空")
        if any(int(h) < 1 for h in self.horizon_candidates):
            raise ValueError("horizon_candidates 必须为正整数")
        if self.decay_kmax < 1:
            raise ValueError("decay_kmax 必须为正整数")
        if not (0.05 <= self.decay_frac <= 0.90):
            raise ValueError("decay_frac 应在 0.05 到 0.90 之间")
        if self.n_groups < 2:
            raise ValueError("分层数必须 >= 2")
        if self.min_obs < 3:
            raise ValueError("min_obs 必须 >= 3")
        if self.ic_lookback_days < 1:
            raise ValueError("ic_lookback_days 必须为正整数")
        if self.initial_assets <= 0:
            raise ValueError("initial_assets 必须为正")
        if not (0.0 <= float(self.constituent_share_min) <= 1.0):
            raise ValueError("constituent_share_min 必须在 0 和 1 之间")
        if self.risk_model not in {"simple", "cne5", "provided"}:
            raise ValueError("risk_model 只能是 simple / cne5 / provided")
        if self.incremental_baseline not in {"auto", "existing", "cne5"}:
            raise ValueError("incremental_baseline 只能是 auto / existing / cne5")
        if self.attribution_model not in {"cne5", "simple"}:
            raise ValueError("attribution_model 只能是 cne5 / simple")
        if self.rebalance_mode not in {"close", "vwap"}:
            raise ValueError("rebalance_mode 只能是 close / vwap")
        if not (0.0 < float(self.vwap_participation) <= 1.0):
            raise ValueError("vwap_participation 必须在 0 和 1 之间")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["horizon_candidates"] = list(self.horizon_candidates)
        payload["existing_factor_names"] = list(self.existing_factor_names)
        return payload

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "PipelineConfig":
        if mapping is None:
            return cls()
        if isinstance(mapping, cls):
            return mapping
        known = {item.name for item in fields(cls)}
        kwargs = {key: value for key, value in dict(mapping).items() if key in known}
        if "horizon_candidates" in kwargs and kwargs["horizon_candidates"] is not None:
            kwargs["horizon_candidates"] = tuple(int(x) for x in kwargs["horizon_candidates"])
        if "existing_factor_names" in kwargs and kwargs["existing_factor_names"] is not None:
            kwargs["existing_factor_names"] = tuple(str(x) for x in kwargs["existing_factor_names"])
        config = cls(**kwargs)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PipelineConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("配置文件必须是 JSON 对象")
        return cls.from_mapping(payload)
