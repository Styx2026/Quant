# -*- coding: utf-8 -*-
"""预计算 CNE5 风格暴露，写入 data/cne5。

构造规则与组合优化相同：市值加权标准化、上市天数、停牌和复牌日不进入行情描述子。
缺描述子的风格会跳过。
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from pipeline.align import align_market_data
from pipeline.cne5_styles import build_available_cne5_styles, save_cne5_styles
from pipeline.io import market_data_from_dir


def _drop_unused(data, aligned: bool = False) -> None:
    data.existing_factors = {}
    data.volatility = None
    data.limit_status = None
    data.benchmark_weight = None
    data.is_st = None
    data.cne5_styles = None
    if aligned:
        data.alpha = None
        data.close = None
        data.industry_weights = None
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="预计算 CNE5 风格因子")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    data = market_data_from_dir(data_dir)
    _drop_unused(data)
    data = align_market_data(data)
    _drop_unused(data, aligned=True)
    result = build_available_cne5_styles(data, use_cache=False)
    save_cne5_styles(result, data_dir / "cne5")
    print("used", result.used_styles)
    print("skipped", result.skipped_styles)
    for note in result.notes:
        print("note", note)


if __name__ == "__main__":
    main()
