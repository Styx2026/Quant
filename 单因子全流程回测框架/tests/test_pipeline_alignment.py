# -*- coding: utf-8 -*-
"""日历、delay、持有期和样本切分的口径核对。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "衰减"))

from factor_decay import align_panels, future_return_panel
from pipeline.align import default_sample_split, holding_return_panel, shift_trading_day
from pipeline.config import PipelineConfig
from pipeline.run import _resolve_windows


def test_decay_uses_return_calendar_not_factor_dates():
    calendar = pd.bdate_range("2024-01-02", periods=8)
    codes = ["000001", "000002"]
    returns = pd.DataFrame(0.01, index=calendar, columns=codes)
    # 因子只在隔日出现。若错误地对日期交集 shift(-1)，会跳到下一个信号日。
    factor = pd.DataFrame(np.nan, index=calendar, columns=codes)
    factor.iloc[0] = [1.0, 2.0]
    factor.iloc[2] = [1.5, 2.5]
    aligned_f, aligned_r = align_panels(factor, returns, calendar=calendar)
    fut = future_return_panel(aligned_r, k=1, mode="point", delay=0)
    assert aligned_f.index.equals(calendar)
    # t=0 的下一交易日是 calendar[1]，不是下一个有因子的 calendar[2]
    assert fut.index[0] == calendar[0]
    assert np.isclose(fut.iloc[0, 0], aligned_r.iloc[1, 0])


def test_holding_return_matches_delay_and_horizon():
    calendar = pd.bdate_range("2024-01-02", periods=8)
    codes = ["000001"]
    close = pd.Series([10, 11, 12, 13, 14, 15, 16, 17], index=calendar, dtype=float)
    returns = close.pct_change().to_frame("000001")
    delay, horizon = 1, 2
    fwd = holding_return_panel(returns, delay, horizon)
    # 信号 calendar[0]，买入 calendar[1]，卖出 calendar[3]
    expected = close.iloc[3] / close.iloc[1] - 1.0
    assert np.isclose(fwd.iloc[0, 0], expected)
    buy = shift_trading_day(calendar, calendar[0], delay)
    sell = shift_trading_day(calendar, buy, horizon)
    assert buy == calendar[1] and sell == calendar[3]


def test_decay_window_cannot_equal_backtest_window():
    calendar = pd.bdate_range("2024-01-02", periods=40)
    cfg = PipelineConfig(
        decay_start="2024-01-02",
        decay_end="2024-02-26",
        backtest_start="2024-01-02",
        backtest_end="2024-02-26",
    )
    try:
        _resolve_windows(calendar, cfg)
    except ValueError as exc:
        assert "不能等于" in str(exc)
    else:
        raise AssertionError("相同窗口应当被拒绝")

    d0, d1, b0, b1 = default_sample_split(calendar, 0.4)
    assert d1 < b0
    assert (d0, d1) != (b0, b1)


if __name__ == "__main__":
    test_decay_uses_return_calendar_not_factor_dates()
    test_holding_return_matches_delay_and_horizon()
    test_decay_window_cannot_equal_backtest_window()
    print("alignment checks passed")
