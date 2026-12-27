# -*- coding: utf-8 -*-
"""可获取 CNE5 风格：缺描述子时跳过，增量检验在无已有因子时回退到这些风格。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.align import align_market_data
from pipeline.cne5_styles import STYLE_ORDER, build_available_cne5_styles, resolve_incremental_factors
from pipeline.sample_data import make_sample_market_data


def test_missing_descriptors_are_skipped():
    data = align_market_data(make_sample_market_data(n_days=180, n_stocks=40, seed=3))
    data.fundamental_descriptors = None
    data.volume = None
    data.shares_outstanding = None
    data.turnover = None
    styles = build_available_cne5_styles(data, use_cache=False)
    assert "size" in styles.used_styles
    assert "book_to_price" in styles.skipped_styles
    assert "earnings_yield" in styles.skipped_styles
    assert "growth" in styles.skipped_styles
    assert "leverage" in styles.skipped_styles
    assert "liquidity" in styles.skipped_styles


def test_default_sample_builds_all_cne5_styles():
    data = align_market_data(make_sample_market_data())
    styles = build_available_cne5_styles(data, use_cache=False)
    assert styles.used_styles == list(STYLE_ORDER)
    assert styles.skipped_styles == []
    last = data.calendar[-1]
    cap = data.market_cap.loc[last]
    for name in STYLE_ORDER:
        values = styles.panels[name].loc[last]
        usable = values.notna() & cap.notna() & (cap > 0)
        cap_mean = float((values[usable] * cap[usable]).sum() / cap[usable].sum())
        assert abs(cap_mean) < 0.05


def test_incremental_falls_back_to_cne5_without_existing_factors():
    data = align_market_data(make_sample_market_data(n_days=180, n_stocks=40, seed=4))
    data.existing_factors = {}
    factors, source = resolve_incremental_factors(data, baseline="auto")
    assert source == "cne5"
    assert "size" in factors
    assert factors["size"].shape[0] == len(data.calendar)


if __name__ == "__main__":
    test_missing_descriptors_are_skipped()
    test_default_sample_builds_all_cne5_styles()
    test_incremental_falls_back_to_cne5_without_existing_factors()
    print("cne5 available style checks passed")
