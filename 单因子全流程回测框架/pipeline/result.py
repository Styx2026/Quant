# -*- coding: utf-8 -*-
"""全流程结果对象。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

import pandas as pd

from pipeline.config import PipelineConfig
from pipeline.schema import MarketData


@dataclass
class PipelineResult:
    config: PipelineConfig
    data: MarketData
    alpha: pd.DataFrame
    scan: dict
    single_factor: Any
    incremental: dict
    portfolio: dict
    attribution: dict
    summary: dict
    output_dir: Path = field(default_factory=lambda: Path("output/pipeline"))

    def __getitem__(self, key: str) -> Any:
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self) -> Iterator[str]:
        yield from (
            "config",
            "data",
            "alpha",
            "scan",
            "single_factor",
            "incremental",
            "portfolio",
            "attribution",
            "summary",
        )

    def to_dict(self) -> dict:
        return {key: getattr(self, key) for key in self.keys()}

    def print_summary(self) -> None:
        print(json.dumps(self.summary, ensure_ascii=False, indent=2, default=str))
        print(f"结果目录: {Path(self.output_dir).resolve()}")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], output_dir: str | Path) -> "PipelineResult":
        return cls(
            config=payload["config"],
            data=payload["data"],
            alpha=payload["alpha"],
            scan=payload["scan"],
            single_factor=payload["single_factor"],
            incremental=payload["incremental"],
            portfolio=payload["portfolio"],
            attribution=payload["attribution"],
            summary=payload["summary"],
            output_dir=Path(output_dir),
        )
