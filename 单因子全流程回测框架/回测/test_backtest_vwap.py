"""VWAP 调仓回测的关键路径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import CASH_KEY
from backtest_vwap import run_backtest


def _panels(dates, stocks, close_value=10.0):
    close = pd.DataFrame(close_value, index=dates, columns=stocks, dtype=float)
    preclose = close.shift(1)
    preclose.iloc[0] = close.iloc[0]
    vwap = close.copy()
    returns = pd.DataFrame(0.0, index=dates, columns=stocks)
    turnover = pd.DataFrame(1e12, index=dates, columns=stocks)
    volume = pd.DataFrame(1e10, index=dates, columns=stocks)
    volatility = pd.DataFrame(0.02, index=dates, columns=stocks)
    limit_status = pd.DataFrame(0, index=dates, columns=stocks)
    suspended = pd.DataFrame(False, index=dates, columns=stocks)
    return {
        "close": close,
        "preclose": preclose,
        "vwap": vwap,
        "returns": returns,
        "turnover": turnover,
        "volume": volume,
        "volatility": volatility,
        "limit_status": limit_status,
        "suspended": suspended,
    }


def test_vwap_trade_uses_vwap_price_and_splits_day() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _panels(dates, stocks)
    panels["vwap"].iloc[0, 0] = 10.0
    panels["close"].iloc[0, 0] = 11.0
    panels["preclose"].iloc[0, 0] = 10.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
        participation_rate=1.0,
    )
    buys = result.trade_log[result.trade_log["side"] == "BUY"]
    assert len(buys) == 1
    assert abs(float(buys.iloc[0]["close"]) - 10.0) < 1e-12
    # 买入后下午从 10 涨到 11，期末资产应高于买入成本后的金额
    assert result.end_assets > 1_000_000.0 * 1.05
    assert result.end_weights[CASH_KEY] >= -1e-12


def test_allday_limit_up_cannot_buy() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _panels(dates, stocks)
    panels["limit_status"].iloc[0, 0] = 1

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
        participation_rate=1.0,
    )
    buys = result.trade_log[result.trade_log["side"] == "BUY"]
    assert dates[0] not in set(pd.to_datetime(buys["date"]))
    assert dates[1] in set(pd.to_datetime(buys["date"]))


def test_participation_cap_leaves_remainder() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _panels(dates, stocks)
    panels["volume"].iloc[0, 0] = 10_000.0
    panels["turnover"].iloc[0, 0] = 100_000.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
        participation_rate=0.10,
    )
    buys = result.trade_log.copy()
    buys["date"] = pd.to_datetime(buys["date"])
    day0 = buys[buys["date"] == dates[0]]
    shares = float((day0["trade_value"] / day0["close"]).sum())
    assert shares <= 1000.0 + 1e-6
    assert dates[1] in set(buys["date"])


def test_non_final_period_stops_before_sell_date() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _panels(dates, stocks)
    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.5, "AAA": 0.5},
        slippage=0.0,
        impact_coef=0.0,
        participation_rate=1.0,
        include_end_date=False,
    )
    assert dates[2] not in result.eod_assets.index
    assert dates[1] in result.eod_assets.index


if __name__ == "__main__":
    test_vwap_trade_uses_vwap_price_and_splits_day()
    test_allday_limit_up_cannot_buy()
    test_participation_cap_leaves_remainder()
    test_non_final_period_stops_before_sell_date()
    print("all vwap tests passed")
