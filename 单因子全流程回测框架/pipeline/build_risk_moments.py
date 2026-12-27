# -*- coding: utf-8 -*-
"""重算并保存 CNE5 调仓日因子协方差和特异方差。

默认读取 data/risk_cache 里已有的日度因子收益和特质收益，
按 2010-01-01 至 2026 年末的交易日估计 USE4 风险，写回同一目录。
有效历史不足的日期会跳过。之后组合回测直接读取这份缓存。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.align import align_market_data
from pipeline.config import PipelineConfig
from pipeline.io import market_data_from_dir
from pipeline.risk import build_cne5_moment_cache, prepare_daily_risk_returns


def main() -> None:
    parser = argparse.ArgumentParser(description="重算并保存 CNE5 协方差和特异方差")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-12-31")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print("读取数据", flush=True)
    data = market_data_from_dir(data_dir)
    data.existing_factors = {}
    data.volume = None
    data.shares_outstanding = None
    data = align_market_data(data)

    config = PipelineConfig(
        risk_model="cne5",
        risk_cache_dir=str(data_dir / "risk_cache"),
        risk_cache_readonly=False,
        min_obs=8,
    )
    print("读取日度因子收益和特质收益", flush=True)
    prepare_daily_risk_returns(data, config, model="cne5")
    build_cne5_moment_cache(data, config, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
