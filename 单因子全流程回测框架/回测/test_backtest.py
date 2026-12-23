"""回测引擎的关键路径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import BUY_COMMISSION, CASH_KEY, SELL_COMMISSION, run_backtest


def _flat_panels(
    dates: pd.DatetimeIndex,
    stocks: list[str],
    close_value: float = 10.0,
) -> dict[str, pd.DataFrame]:
    close = pd.DataFrame(close_value, index=dates, columns=stocks, dtype=float)
    returns = pd.DataFrame(0.0, index=dates, columns=stocks)
    turnover = pd.DataFrame(1e12, index=dates, columns=stocks)  # 成交额极大，冲击近似 0
    volatility = pd.DataFrame(0.02, index=dates, columns=stocks)
    limit_status = pd.DataFrame(0, index=dates, columns=stocks)
    suspended = pd.DataFrame(False, index=dates, columns=stocks)
    return {
        "close": close,
        "returns": returns,
        "turnover": turnover,
        "volatility": volatility,
        "limit_status": limit_status,
        "suspended": suspended,
    }


def test_unconstrained_buy_costs_and_next_day_return() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["returns"].iloc[1, 0] = 0.10

    initial_assets = 10_000_000.0
    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=initial_assets,
        target_weights={CASH_KEY: 0.5, "AAA": 0.5},
        slippage=0.0,
        impact_coef=0.0,
    )

    buy_value = 0.5 * initial_assets
    cost = buy_value * BUY_COMMISSION
    cash_after = initial_assets - buy_value - cost
    stock_after = buy_value * 1.10
    expected_assets = stock_after + cash_after

    assert result.rebalance_complete
    assert result.rebalance_complete_date == dates[0]
    assert abs(result.end_assets - expected_assets) < 1e-6
    assert abs(result.end_weights["AAA"] - stock_after / expected_assets) < 1e-10
    assert abs(result.end_weights[CASH_KEY] + result.end_weights["AAA"] - 1.0) < 1e-12
    assert list(result.daily_assets.index) == [dates[1]]
    assert dates[0] not in result.daily_weights.index
    assert abs(result.daily_assets.iloc[-1] - result.end_assets) < 1e-12
    assert abs(result.daily_weights.iloc[-1]["AAA"] - result.end_weights["AAA"]) < 1e-12


def test_limit_up_cannot_buy_then_continue_next_day() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].iloc[0, 0] = 1  # T 日涨停，无法买入

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    buys = result.trade_log[result.trade_log["side"] == "BUY"]
    assert dates[0] not in set(pd.to_datetime(buys["date"]))
    assert dates[1] in set(pd.to_datetime(buys["date"]))
    assert result.rebalance_complete
    assert result.rebalance_complete_date == dates[1]
    assert result.end_weights["AAA"] > 0.99


def test_limit_down_cannot_sell() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].iloc[0, 0] = -1

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 0.0, "AAA": 1.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 1.0, "AAA": 0.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    sells_t = result.trade_log[
        (result.trade_log["side"] == "SELL") & (pd.to_datetime(result.trade_log["date"]) == dates[0])
    ]
    assert sells_t.empty
    # T+1 未跌停，继续卖出
    sells_t1 = result.trade_log[
        (result.trade_log["side"] == "SELL") & (pd.to_datetime(result.trade_log["date"]) == dates[1])
    ]
    assert not sells_t1.empty
    assert result.end_weights[CASH_KEY] > 0.99


def test_suspension_blocks_trade() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA", "BBB"]
    panels = _flat_panels(dates, stocks)
    panels["suspended"].iloc[0, 0] = True

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={"AAA": 0.5, "BBB": 0.5, CASH_KEY: 0.0},
        initial_assets=1_000_000.0,
        target_weights={"AAA": 0.0, "BBB": 1.0, CASH_KEY: 0.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    t_trades = result.trade_log[pd.to_datetime(result.trade_log["date"]) == dates[0]]
    assert "AAA" not in set(t_trades["stock"])
    # BBB 在 T 日可以买入；AAA 停牌卖不出，因此调仓未完成
    assert not result.trade_log.empty
    t1_trades = result.trade_log[pd.to_datetime(result.trade_log["date"]) == dates[1]]
    assert "AAA" in set(t1_trades["stock"])


def test_sell_uses_stamp_tax() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    initial_assets = 1_000_000.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={"AAA": 1.0, CASH_KEY: 0.0},
        initial_assets=initial_assets,
        target_weights={"AAA": 0.0, CASH_KEY: 1.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    expected_assets = initial_assets * (1.0 - SELL_COMMISSION)
    assert abs(result.end_assets - expected_assets) < 1e-6
    assert abs(result.end_weights[CASH_KEY] - 1.0) < 1e-12


def test_full_investment_completes_despite_costs() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    assert result.rebalance_complete
    assert result.rebalance_complete_date == dates[0]
    buys = result.trade_log[result.trade_log["side"] == "BUY"]
    assert len(buys) == 1
    assert pd.Timestamp(buys.iloc[0]["date"]) == dates[0]
    assert result.end_weights["AAA"] > 0.999


def test_holding_period_daily_outputs_exclude_rebalance_day() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["returns"].iloc[1, 0] = 0.10
    panels["returns"].iloc[2, 0] = -0.05
    panels["limit_status"].iloc[0, 0] = 1  # T 日涨停，T+1 才买入

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=3,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    expected_dates = list(dates[1:4])
    assert list(result.daily_assets.index) == expected_dates
    assert list(result.daily_weights.index) == expected_dates
    assert dates[0] not in result.daily_assets.index
    assert CASH_KEY in result.daily_weights.columns
    assert (result.daily_weights.sum(axis=1) - 1.0).abs().max() < 1e-12
    # T+1 收盘完成买入后，权重应接近满仓股票
    assert result.daily_weights.loc[dates[1], "AAA"] > 0.99
    # 最后一天与期末一致
    assert abs(result.daily_assets.iloc[-1] - result.end_assets) < 1e-12
    pd.testing.assert_series_equal(
        result.daily_weights.iloc[-1],
        result.end_weights,
        check_names=False,
    )
    # T+2 收益 -5% 应反映在总资产上
    assert result.daily_assets.loc[dates[2]] < result.daily_assets.loc[dates[1]]


def test_completed_stock_stays_frozen_while_other_stock_retries() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA", "BBB"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].iloc[0, 0] = 1  # T 日 AAA 涨停，无法买入
    panels["returns"].iloc[1, 1] = 0.10  # T+1 BBB 上涨，权重漂移

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={"AAA": 0.0, "BBB": 0.5, CASH_KEY: 0.5},
        initial_assets=1_000_000.0,
        target_weights={"AAA": 0.5, "BBB": 0.5, CASH_KEY: 0.0},
        slippage=0.0,
        impact_coef=0.0,
    )

    trades = result.trade_log.copy()
    trades["date"] = pd.to_datetime(trades["date"])
    t_trades = trades[trades["date"] == dates[0]]
    t1_trades = trades[trades["date"] == dates[1]]
    assert "AAA" not in set(t_trades["stock"])
    assert "BBB" not in set(t_trades["stock"])
    assert "AAA" in set(t1_trades["stock"])
    assert "BBB" not in set(t1_trades["stock"])
    assert result.rebalance_complete
    assert result.rebalance_complete_date == dates[1]


def test_impact_increases_with_participation() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["turnover"].iloc[0, 0] = 1_000_000.0
    panels["volatility"].iloc[0, 0] = 0.02

    common = dict(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=100_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=1.0,
    )
    result = run_backtest(**common)
    buy = result.trade_log.iloc[0]
    participation = buy["trade_value"] / 1_000_000.0
    expected_impact_cost = buy["trade_value"] * 0.02 * np.sqrt(participation)
    assert abs(buy["impact_cost"] - expected_impact_cost) < 1e-6
    assert result.end_assets < 100_000.0


if __name__ == "__main__":
    test_unconstrained_buy_costs_and_next_day_return()
    test_limit_up_cannot_buy_then_continue_next_day()
    test_limit_down_cannot_sell()
    test_suspension_blocks_trade()
    test_sell_uses_stamp_tax()
    test_full_investment_completes_despite_costs()
    test_holding_period_daily_outputs_exclude_rebalance_day()
    test_completed_stock_stays_frozen_while_other_stock_retries()
    test_impact_increases_with_participation()
    print("all tests passed")
