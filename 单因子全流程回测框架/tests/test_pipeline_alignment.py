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
from pipeline.align import (
    constituent_benchmark_returns,
    default_sample_split,
    holding_return_panel,
    ic_forward_return_panel,
    shift_trading_day,
    vwap_holding_return_panel,
)
from pipeline.schema import MarketData
from pipeline.config import PipelineConfig
from pipeline.portfolio import _benchmark_returns, _close_holdings_on_or_before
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


def test_vwap_holding_return_matches_buy_and_sell_vwap():
    calendar = pd.bdate_range("2024-01-02", periods=8)
    close = pd.DataFrame({"000001": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]}, index=calendar)
    preclose = close.shift(1)
    preclose.iloc[0] = close.iloc[0]
    vwap = pd.DataFrame({"000001": [10.2, 10.8, 11.7, 12.6, 13.5, 14.4, 15.3, 16.2]}, index=calendar)
    delay, horizon = 1, 2
    fwd = vwap_holding_return_panel(close, preclose, vwap, delay, horizon)
    # 信号 calendar[0]，买入 calendar[1] 的 VWAP，卖出 calendar[3] 的 VWAP
    expected = float(vwap.iloc[3, 0] / vwap.iloc[1, 0] - 1.0)
    assert np.isclose(fwd.iloc[0, 0], expected)
    afternoon = close.iloc[1, 0] / vwap.iloc[1, 0]
    middle = close.iloc[2, 0] / preclose.iloc[2, 0]
    morning = vwap.iloc[3, 0] / preclose.iloc[3, 0]
    assert np.isclose(fwd.iloc[0, 0], afternoon * middle * morning - 1.0)


def test_ic_forward_return_follows_rebalance_mode():
    calendar = pd.bdate_range("2024-01-02", periods=8)
    close = pd.DataFrame({"000001": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]}, index=calendar)
    preclose = close.shift(1)
    preclose.iloc[0] = close.iloc[0]
    vwap = pd.DataFrame({"000001": [10.2, 10.8, 11.7, 12.6, 13.5, 14.4, 15.3, 16.2]}, index=calendar)
    returns = close.pct_change()
    data = MarketData(
        calendar=calendar,
        close=close,
        returns=returns,
        alpha=close.copy(),
        market_cap=close.copy(),
        industry=pd.Series({"000001": "bank"}),
        industry_weights=pd.Series({"bank": 1.0}),
        preclose=preclose,
        vwap=vwap,
    )
    close_fwd = ic_forward_return_panel(data, PipelineConfig(delay=1, rebalance_mode="close"), 2)
    vwap_fwd = ic_forward_return_panel(data, PipelineConfig(delay=1, rebalance_mode="vwap"), 2)
    assert np.isclose(close_fwd.iloc[0, 0], close.iloc[3, 0] / close.iloc[1, 0] - 1.0)
    assert np.isclose(vwap_fwd.iloc[0, 0], vwap.iloc[3, 0] / vwap.iloc[1, 0] - 1.0)
    assert not np.isclose(close_fwd.iloc[0, 0], vwap_fwd.iloc[0, 0])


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


def test_optimizer_holdings_stop_at_signal_close():
    signal = pd.Timestamp("2012-07-16")
    trade = pd.Timestamp("2012-07-17")
    eod_weights = {
        signal: pd.Series({"000001": 0.4, "CASH": 0.6}),
        trade: pd.Series({"000001": 0.1, "CASH": 0.9}),
    }
    eod_assets = {signal: 100.0, trade: 90.0}
    weights, assets = _close_holdings_on_or_before(
        signal,
        eod_weights,
        eod_assets,
        {"CASH": 1.0},
        80.0,
    )
    assert assets == 100.0
    assert weights["000001"] == 0.4
    assert weights["CASH"] == 0.6

    first_weights, first_assets = _close_holdings_on_or_before(
        signal,
        {},
        {},
        {"CASH": 1.0},
        80.0,
    )
    assert first_assets == 80.0
    assert first_weights == {"CASH": 1.0}


def test_benchmark_uses_lagged_constituent_weights_and_dividend_returns():
    calendar = pd.bdate_range("2024-01-02", periods=4)
    close = pd.DataFrame({"000001": [10.0, 10.0, 9.5, 9.6], "000002": [20.0, 20.2, 20.2, 20.4]}, index=calendar)
    preclose = close.shift(1)
    preclose.iloc[0] = close.iloc[0]
    preclose.iloc[2, 0] = 9.5  # 000001 除息，preclose 已下调，当日含分红收益为 0
    returns = close / preclose - 1.0
    weights = pd.DataFrame({"000001": [0.6, 0.6, 0.5, 0.5], "000002": [0.4, 0.4, 0.5, 0.5]}, index=calendar)
    bench = constituent_benchmark_returns(weights, returns)
    assert float(bench.iloc[0]) == 0.0
    assert np.isclose(bench.iloc[1], 0.6 * 0.0 + 0.4 * (20.2 / 20.0 - 1.0))
    assert np.isclose(bench.iloc[2], 0.6 * 0.0 + 0.4 * 0.0)
    data = MarketData(
        calendar=calendar,
        close=close,
        returns=returns,
        alpha=close.copy(),
        market_cap=close.copy(),
        industry=pd.Series({"000001": "银行", "000002": "银行"}),
        industry_weights=pd.Series({"银行": 1.0}),
        benchmark_weight=weights,
        benchmark_return=bench,
        preclose=preclose,
    )
    ret = _benchmark_returns(data, calendar[1:])
    assert float(ret.iloc[0]) == 0.0
    assert np.isclose(ret.iloc[1], bench.iloc[2])
    assert np.isclose(ret.iloc[2], bench.iloc[3])


if __name__ == "__main__":
    test_decay_uses_return_calendar_not_factor_dates()
    test_holding_return_matches_delay_and_horizon()
    test_vwap_holding_return_matches_buy_and_sell_vwap()
    test_ic_forward_return_follows_rebalance_mode()
    test_decay_window_cannot_equal_backtest_window()
    test_optimizer_holdings_stop_at_signal_close()
    test_benchmark_uses_lagged_constituent_weights_and_dividend_returns()
    print("alignment checks passed")
