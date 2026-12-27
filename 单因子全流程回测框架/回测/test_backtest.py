"""回测引擎的关键路径测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import (
    BUY_COMMISSION,
    CASH_KEY,
    SELL_COMMISSION,
    _allocate_lot_targets,
    _round_target_shares,
    run_backtest,
)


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


def test_unfinished_buy_does_not_reverse_after_price_rise() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA", "BBB"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].iloc[0, 1] = -1  # T 日 BBB 跌停，卖不出
    panels["returns"].iloc[1, 0] = 1.00  # T+1 AAA 大涨
    panels["close"].iloc[1, 0] = 20.0
    panels["close"].iloc[2, 0] = 20.0
    panels["close"].iloc[3, 0] = 20.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={"AAA": 0.0, "BBB": 0.5, CASH_KEY: 0.5},
        initial_assets=1_000_000.0,
        target_weights={"AAA": 0.5, "BBB": 0.0, CASH_KEY: 0.5},
        slippage=0.0,
        impact_coef=0.0,
    )

    trades = result.trade_log.copy()
    trades["date"] = pd.to_datetime(trades["date"])
    aaa = trades[trades["stock"] == "AAA"]
    assert not aaa.empty
    assert set(aaa["side"]) == {"BUY"}
    t1_aaa = aaa[aaa["date"] == dates[1]]
    assert not t1_aaa.empty
    assert set(t1_aaa["side"]) == {"BUY"}


def test_unfinished_sell_does_not_reverse_after_price_drop() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].iloc[0, 0] = -1  # T 日跌停，卖不出
    panels["returns"].iloc[1, 0] = -0.60
    panels["close"].iloc[1, 0] = 4.0
    panels["close"].iloc[2, 0] = 4.0
    panels["close"].iloc[3, 0] = 4.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={"AAA": 1.0, CASH_KEY: 0.0},
        initial_assets=1_000_000.0,
        target_weights={"AAA": 0.5, CASH_KEY: 0.5},
        slippage=0.0,
        impact_coef=0.0,
    )

    trades = result.trade_log.copy()
    trades["date"] = pd.to_datetime(trades["date"])
    assert dates[0] not in set(trades["date"])
    t1 = trades[trades["date"] == dates[1]]
    assert not t1.empty
    assert set(t1["side"]) == {"SELL"}
    assert set(trades["side"]) == {"SELL"}


def test_target_shares_use_signal_nav_and_trade_preclose() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["close"].iloc[0, 0] = 20.0
    panels["close"].iloc[1:, 0] = 10.0
    panels["preclose"] = panels["close"].shift(1)
    panels["preclose"].iloc[0, 0] = 20.0
    panels["preclose"].iloc[1, 0] = 10.0  # 调仓日除权，preclose 已调整
    panels["returns"].iloc[1, 0] = 0.0

    # 信号日全是现金，净值 100 万。调仓日 preclose 为 10，目标权重 50%，目标股数 50000。
    # 调仓日收盘价 10，买满对应成交金额约 50 万。若误用信号日收盘价 20，成交金额会接近 25 万。
    cash_start = run_backtest(
        **panels,
        rebalance_date=dates[1],
        signal_date=dates[0],
        signal_nav=1_000_000.0,
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.5, "AAA": 0.5},
        slippage=0.0,
        impact_coef=0.0,
    )
    cash_buy = cash_start.trade_log[cash_start.trade_log["side"] == "BUY"]
    assert len(cash_buy) == 1
    buy_value = float(cash_buy.iloc[0]["trade_value"])
    assert 450_000.0 < buy_value < 550_000.0

    # 信号日持有 25000 股。除权后持股变为 50000 股，正好等于新的目标股数，不应再交易。
    held = run_backtest(
        **panels,
        rebalance_date=dates[1],
        signal_date=dates[0],
        signal_nav=1_000_000.0,
        horizon_days=1,
        initial_weights={CASH_KEY: 0.5, "AAA": 0.5},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.5, "AAA": 0.5},
        slippage=0.0,
        impact_coef=0.0,
    )
    assert held.trade_log.empty
    assert held.rebalance_complete


def test_target_shares_round_to_board_lot() -> None:
    assert _round_target_shares(149.0, "000001") == 100.0
    assert _round_target_shares(150.0, "000001") == 200.0
    assert _round_target_shares(49.0, "000001") == 0.0
    assert _round_target_shares(199.4, "688001") == 200.0
    assert _round_target_shares(99.4, "688001") == 0.0
    assert _round_target_shares(200.5, "688001") == 201.0  # 四舍五入，0.5 进位


def test_lot_allocation_keeps_cash_and_nav() -> None:
    codes = ["AAA", "BBB", "CCC"]
    raw = np.array([3350.0, 3350.0, 3300.0])
    price = np.array([10.0, 10.0, 10.0])
    locked = np.array([True, True, True])
    target, cash_left = _allocate_lot_targets(raw, price, codes, locked, 0.0, 100_000.0)
    allocated = float(np.sum(target * price))
    assert cash_left >= 0.0
    assert abs(allocated + cash_left - 100_000.0) < 1e-8
    assert np.all(np.mod(target, 100.0) == 0.0)
    # 独立四舍五入会得到 3400+3400+3300，市值 101000，超过净值，必须减持一手
    assert allocated <= 100_000.0
    assert set(target.tolist()) <= {3300.0, 3400.0}


def test_trades_use_board_lots_and_cash_stays_non_negative() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA", "BBB"]
    panels = _flat_panels(dates, stocks)
    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=1,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0, "BBB": 0.0},
        initial_assets=100_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 0.335, "BBB": 0.665},
        slippage=0.0,
        impact_coef=0.0,
    )
    buys = result.trade_log[result.trade_log["side"] == "BUY"]
    assert not buys.empty
    shares = buys["trade_value"] / buys["close"]
    assert np.all(np.mod(np.round(shares, 6), 100.0) == 0.0)
    assert result.end_weights[CASH_KEY] >= -1e-12
    assert result.end_assets <= 100_000.0 + 1e-8
    bought_value = float(buys["trade_value"].sum())
    assert bought_value <= 100_000.0 + 1e-8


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


def test_non_final_period_stops_before_sell_date() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    result = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.5, "AAA": 0.5},
        slippage=0.0,
        impact_coef=0.0,
        include_end_date=False,
    )
    assert dates[2] not in result.eod_assets.index
    assert dates[1] in result.eod_assets.index
    trades = result.trade_log.copy()
    if not trades.empty:
        trades["date"] = pd.to_datetime(trades["date"])
        assert dates[2] not in set(trades["date"])


def test_signal_before_rebalance_applies_trade_day_return() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["AAA"]
    panels = _flat_panels(dates, stocks)
    panels["close"].iloc[1:, 0] = 11.0
    panels["returns"].iloc[1, 0] = 0.10
    panels["preclose"] = panels["close"].shift(1)
    panels["preclose"].iloc[0, 0] = 10.0

    result = run_backtest(
        **panels,
        rebalance_date=dates[1],
        signal_date=dates[0],
        signal_nav=1_000_000.0,
        horizon_days=1,
        initial_weights={CASH_KEY: 0.0, "AAA": 1.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0},
        slippage=0.0,
        impact_coef=0.0,
    )
    assert result.trade_log.empty
    assert abs(result.eod_assets.loc[dates[1]] - 1_100_000.0) < 1e-6
    assert abs(result.end_assets - 1_100_000.0) < 1e-6


def test_next_rebalance_uses_only_new_target() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    stocks = ["AAA", "BBB"]
    panels = _flat_panels(dates, stocks)
    panels["limit_status"].loc[dates[0], "AAA"] = 1
    panels["limit_status"].loc[dates[1], "AAA"] = 1

    first = run_backtest(
        **panels,
        rebalance_date=dates[0],
        horizon_days=2,
        initial_weights={CASH_KEY: 1.0, "AAA": 0.0, "BBB": 0.0},
        initial_assets=1_000_000.0,
        target_weights={CASH_KEY: 0.0, "AAA": 1.0, "BBB": 0.0},
        slippage=0.0,
        impact_coef=0.0,
        include_end_date=False,
    )
    assert not first.rebalance_complete
    assert dates[2] not in first.eod_assets.index

    second = run_backtest(
        **panels,
        rebalance_date=dates[2],
        signal_date=dates[1],
        signal_nav=float(first.end_assets),
        horizon_days=2,
        initial_weights={str(k): float(v) for k, v in first.end_weights.items()},
        initial_assets=float(first.end_assets),
        target_weights={CASH_KEY: 0.0, "AAA": 0.0, "BBB": 1.0},
        slippage=0.0,
        impact_coef=0.0,
        include_end_date=True,
    )
    trades = second.trade_log.copy()
    trades["date"] = pd.to_datetime(trades["date"])
    day_trades = trades[trades["date"] == dates[2]]
    assert "AAA" not in set(day_trades["stock"])
    assert "BBB" in set(day_trades.loc[day_trades["side"] == "BUY", "stock"])
    assert second.end_weights["BBB"] > 0.99
    assert second.end_weights.get("AAA", 0.0) < 1e-8


if __name__ == "__main__":
    test_unconstrained_buy_costs_and_next_day_return()
    test_limit_up_cannot_buy_then_continue_next_day()
    test_limit_down_cannot_sell()
    test_suspension_blocks_trade()
    test_sell_uses_stamp_tax()
    test_full_investment_completes_despite_costs()
    test_holding_period_daily_outputs_exclude_rebalance_day()
    test_completed_stock_stays_frozen_while_other_stock_retries()
    test_unfinished_buy_does_not_reverse_after_price_rise()
    test_unfinished_sell_does_not_reverse_after_price_drop()
    test_target_shares_use_signal_nav_and_trade_preclose()
    test_target_shares_round_to_board_lot()
    test_lot_allocation_keeps_cash_and_nav()
    test_trades_use_board_lots_and_cash_stays_non_negative()
    test_impact_increases_with_participation()
    test_non_final_period_stops_before_sell_date()
    test_signal_before_rebalance_applies_trade_day_return()
    test_next_rebalance_uses_only_new_target()
    print("all tests passed")
