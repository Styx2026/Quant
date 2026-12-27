# -*- coding: utf-8 -*-
"""全流程封装入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Union

from pipeline.config import PipelineConfig
from pipeline.io import as_market_data
from pipeline.result import PipelineResult
from pipeline.run import run_pipeline
from pipeline.sample_data import make_sample_market_data
from pipeline.schema import MarketData

DataLike = Union[MarketData, Mapping[str, Any], str, Path]
ConfigLike = Union[PipelineConfig, Mapping[str, Any], str, Path, None]


def as_config(config: ConfigLike) -> PipelineConfig:
    if config is None:
        return PipelineConfig()
    if isinstance(config, PipelineConfig):
        config.validate()
        return config
    if isinstance(config, (str, Path)):
        return PipelineConfig.from_json(config)
    if isinstance(config, Mapping):
        return PipelineConfig.from_mapping(config)
    raise TypeError("config 必须是 PipelineConfig、字典或 JSON 路径")


class FactorPipeline:
    """单因子全流程。

    输入可以是 MarketData、字段字典或数据目录。
    调用 run() 后得到 PipelineResult。
    """

    def __init__(self, data: DataLike, config: ConfigLike = None):
        self.config = as_config(config)
        self.data = as_market_data(data)
        if not self.config.existing_factor_names and self.data.existing_factors:
            self.config.existing_factor_names = tuple(self.data.existing_factors)
        self.result: Optional[PipelineResult] = None

    @classmethod
    def from_dir(cls, data_dir: Union[str, Path], config: ConfigLike = None) -> "FactorPipeline":
        return cls(data_dir, config)

    @classmethod
    def demo(cls, config: ConfigLike = None, **sample_kwargs) -> "FactorPipeline":
        return cls(make_sample_market_data(**sample_kwargs), config)

    def run(self) -> PipelineResult:
        self.result = run_pipeline(self.data, self.config)
        return self.result

    def summary(self) -> dict:
        if self.result is None:
            raise RuntimeError("请先调用 run()")
        return self.result.summary
