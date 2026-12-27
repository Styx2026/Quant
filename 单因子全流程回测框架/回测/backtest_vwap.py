"""
A 股 VWAP 调仓回测。

尾盘回测仍使用 backtest.py。本文件只处理 VWAP 成交。

调仓日先按 VWAP/preclose 给旧持仓计上午收益，再按当日 VWAP 成交，
然后按 close/VWAP 给新持仓计下午收益。
全天涨停不能买，全天跌停不能卖。
单只股票当日成交股数不超过参与率上限乘以当日成交量，
成交金额不超过参与率上限乘以当日成交额。
非最后一期做到卖出日前一交易日收盘；
卖出日的上午收益、VWAP 成交和下午收益留给下一期。
最后一期做到卖出日收盘。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from backtest import (  # noqa: E402
    BUY_COMMISSION,
    CASH_KEY,
    DEFAULT_IMPACT_COEF,
    SELL_COMMISSION,
    VALUE_TOL,
    WEIGHT_TOL,
    BacktestResult,
    _align_limit_status,
    _allocate_lot_targets,
    _buy_shares_toward,
    _fit_buy_shares_to_cash,
    _nav_on_signal_date,
    _normalize_panel,
    _normalize_weights,
    _panel_values,
    _participation_impact_array,
    _is_star_board,
    _sell_shares_toward,
    _to_bool_panel,
    _weights_from_holdings,
)

DEFAULT_PARTICIPATION = 0.10


def _segment_growth(numer: np.ndarray, denom: np.ndarray, suspended: np.ndarray) -> np.ndarray:
    growth = np.ones(len(numer), dtype=float)
    ok = (
        (~suspended)
        & np.isfinite(numer)
        & np.isfinite(denom)
        & (numer > 0)
        & (denom > 0)
    )
    growth[ok] = numer[ok] / denom[ok]
    return growth


def run_backtest(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    turnover: pd.DataFrame,
    volatility: pd.DataFrame,
    limit_status: pd.DataFrame,
    suspended: pd.DataFrame,
    rebalance_date: Any,
    horizon_days: int,
    initial_weights: Mapping[str, float] | pd.Series,
    initial_assets: float,
    target_weights: Mapping[str, float] | pd.Series,
    slippage: float,
    impact_coef: float = DEFAULT_IMPACT_COEF,
    cash_return: float = 0.0,
    signal_date: Any = None,
    signal_nav: float | None = None,
    preclose: pd.DataFrame | None = None,
    vwap: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
    participation_rate: float = DEFAULT_PARTICIPATION,
    include_end_date: bool = True,
) -> BacktestResult:
    """运行一期 VWAP 调仓回测。

    limit_status 使用全天涨跌停：1=全天涨停，-1=全天跌停。
    include_end_date=False 时，本期做到卖出日前一交易日收盘，卖出日留给下一期。
    """
    if horizon_days < 1:
        raise ValueError("HORIZON_DAYS 必须为正整数")
    if initial_assets <= 0:
        raise ValueError("期初总资产必须为正")
    if slippage < 0:
        raise ValueError("滑点不能为负")
    if impact_coef < 0:
        raise ValueError("冲击成本系数不能为负")
    if not (0.0 < float(participation_rate) <= 1.0):
        raise ValueError("参与率上限必须在 0 和 1 之间")
    if vwap is None:
        raise ValueError("VWAP 调仓需要 vwap")
    if volume is None:
        raise ValueError("VWAP 调仓需要 volume")

    close = _normalize_panel(close, "close")
    if preclose is None:
        preclose = close.shift(1)
        preclose.iloc[0] = close.iloc[0]
    else:
        preclose = _normalize_panel(preclose, "preclose")
    returns = _normalize_panel(returns, "returns")
    turnover = _normalize_panel(turnover, "turnover")
    volume = _normalize_panel(volume, "volume")
    volatility = _normalize_panel(volatility, "volatility")
    vwap = _normalize_panel(vwap, "vwap")
    limit_up, limit_down = _align_limit_status(limit_status)
    suspended = _to_bool_panel(suspended, "suspended")

    init_w = _normalize_weights(initial_weights, "initial_weights")
    tgt_w = _normalize_weights(target_weights, "target_weights")
    stocks = sorted(
        stock
        for stock in set(init_w.index).union(tgt_w.index) - {CASH_KEY}
        if float(init_w.get(stock, 0.0)) != 0.0 or float(tgt_w.get(stock, 0.0)) != 0.0
    )
    if not stocks:
        raise ValueError("权重中没有股票")

    panels = {
        "close": close,
        "preclose": preclose,
        "returns": returns,
        "turnover": turnover,
        "volume": volume,
        "volatility": volatility,
        "vwap": vwap,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "suspended": suspended,
    }
    for name, panel in panels.items():
        missing_cols = [s for s in stocks if s not in panel.columns]
        if missing_cols:
            raise ValueError(f"{name} 缺少股票列: {missing_cols}")

    calendar = close.index
    t0 = pd.Timestamp(rebalance_date).normalize()
    if t0 not in calendar:
        raise ValueError(f"调仓日 {t0.date()} 不在收盘价交易日历中")
    s0 = t0 if signal_date is None else pd.Timestamp(signal_date).normalize()
    if s0 not in calendar:
        raise ValueError(f"信号日 {s0.date()} 不在收盘价交易日历中")
    if s0 > t0:
        raise ValueError(f"信号日 {s0.date()} 不能晚于调仓日 {t0.date()}")
    t_loc = int(calendar.get_loc(t0))
    end_loc = t_loc + int(horizon_days)
    if end_loc >= len(calendar):
        raise ValueError(
            f"交易日历不足以覆盖 T+{horizon_days}：T={t0.date()}，日历末日={calendar[-1].date()}"
        )
    period_dates = calendar[t_loc : end_loc + 1]
    if not include_end_date:
        if len(period_dates) < 2:
            raise ValueError("非最后一期至少要覆盖调仓日")
        period_dates = period_dates[:-1]
    for name, panel in panels.items():
        missing_dates = [d for d in period_dates if d not in panel.index]
        if missing_dates:
            raise ValueError(f"{name} 缺少区间内日期: {[str(d.date()) for d in missing_dates]}")

    stock_values = np.array([float(init_w.get(s, 0.0)) * float(initial_assets) for s in stocks], dtype=float)
    cash = float(init_w[CASH_KEY]) * float(initial_assets)
    target_stock = np.array([float(tgt_w.get(s, 0.0)) for s in stocks], dtype=float)
    if signal_nav is None:
        if s0 == t0:
            signal_nav = float(initial_assets)
        else:
            signal_nav = _nav_on_signal_date(
                stock_values, cash, returns, suspended, calendar, s0, t0, stocks, cash_return
            )
    signal_nav = float(signal_nav)
    if not np.isfinite(signal_nav) or signal_nav <= 0:
        raise ValueError("信号日收盘净值必须为正")

    ref_price = np.full(len(stocks), np.nan)
    lock_price = np.full(len(stocks), np.nan)
    raw_target_shares = np.zeros(len(stocks), dtype=float)
    current_shares = np.zeros(len(stocks), dtype=float)
    target_shares = np.zeros(len(stocks), dtype=float)
    locked_buy = np.zeros(len(stocks), dtype=bool)
    locked_sell = np.zeros(len(stocks), dtype=bool)
    share_ready = np.zeros(len(stocks), dtype=bool)

    def _refresh_trade_direction() -> None:
        ready = share_ready
        gap_value = (target_shares[ready] - current_shares[ready]) * lock_price[ready]
        locked_buy[ready] = gap_value > VALUE_TOL
        locked_sell[ready] = gap_value < -VALUE_TOL

    def _lock_shares(dt) -> None:
        vwap_now = _panel_values(vwap, dt, stocks).astype(float)
        preclose_now = _panel_values(preclose, dt, stocks).astype(float)
        price_now = np.where(np.isfinite(vwap_now) & (vwap_now > 0), vwap_now, preclose_now)
        lock_now = np.where(np.isfinite(preclose_now) & (preclose_now > 0), preclose_now, price_now)
        ready_now = (
            ~share_ready
            & np.isfinite(price_now)
            & (price_now > 0)
            & np.isfinite(lock_now)
            & (lock_now > 0)
        )
        if not bool(np.any(ready_now)):
            return
        already_locked = share_ready.copy()
        ref_price[ready_now] = price_now[ready_now]
        lock_price[ready_now] = lock_now[ready_now]
        current_shares[ready_now] = stock_values[ready_now] / price_now[ready_now]
        raw_target_shares[ready_now] = target_stock[ready_now] * signal_nav / lock_now[ready_now]
        share_ready[ready_now] = True
        reserved = float(np.sum(target_stock[~share_ready]) * signal_nav)
        reserved += float(np.sum(target_shares[already_locked] * lock_price[already_locked]))
        allocated_targets, _cash_left = _allocate_lot_targets(
            raw_target_shares, lock_price, stocks, ready_now, reserved, signal_nav
        )
        target_shares[ready_now] = allocated_targets[ready_now]
        _refresh_trade_direction()

    trade_rows: list[dict[str, Any]] = []
    holding_assets: dict[pd.Timestamp, float] = {}
    holding_weights: dict[pd.Timestamp, pd.Series] = {}
    close_assets: dict[pd.Timestamp, float] = {}
    close_weights: dict[pd.Timestamp, pd.Series] = {}
    rebalance_complete = False
    rebalance_complete_date: pd.Timestamp | None = None
    frozen = np.zeros(len(stocks), dtype=bool)
    weight_columns = list(stocks) + [CASH_KEY]
    end_date = period_dates[-1]

    def _snapshot_weights() -> pd.Series:
        values = pd.Series(stock_values, index=stocks, dtype=float)
        return _weights_from_holdings(values, cash).reindex(weight_columns).fillna(0.0)

    def _cap_shares(plan: np.ndarray, price: np.ndarray, vol: np.ndarray, amount: np.ndarray) -> np.ndarray:
        capped = plan.copy()
        for j in range(len(stocks)):
            if capped[j] <= 0:
                continue
            share_cap = participation_rate * vol[j] if np.isfinite(vol[j]) and vol[j] > 0 else 0.0
            if np.isfinite(amount[j]) and amount[j] > 0 and np.isfinite(price[j]) and price[j] > 0:
                share_cap = min(share_cap, participation_rate * amount[j] / price[j])
            capped[j] = min(capped[j], max(share_cap, 0.0))
            if capped[j] + 1e-8 < plan[j]:
                # 上限也按交易单位向下取整
                if _is_star_board(stocks[j]):
                    capped[j] = float(np.floor(capped[j] + 1e-8))
                    if 0 < capped[j] < 200 and current_shares[j] <= 1e-8:
                        capped[j] = 0.0
                else:
                    capped[j] = float(np.floor(capped[j] / 100.0 + 1e-8) * 100.0)
        return capped

    for dt in period_dates:
        pre_row = _panel_values(preclose, dt, stocks).astype(float)
        vwap_row = _panel_values(vwap, dt, stocks).astype(float)
        close_row = _panel_values(close, dt, stocks).astype(float)
        sus_row = _panel_values(suspended, dt, stocks).astype(bool)
        stock_values *= _segment_growth(vwap_row, pre_row, sus_row)
        cash *= 1.0 + float(cash_return)

        if bool(frozen.all()):
            rebalance_complete = True
            stock_values *= _segment_growth(close_row, vwap_row, sus_row)
            cash *= 1.0 + float(cash_return)
            nav = float(stock_values.sum() + cash)
            close_assets[dt] = nav
            close_weights[dt] = _snapshot_weights()
            holding_assets[dt] = nav
            holding_weights[dt] = close_weights[dt]
            continue

        turn_row = _panel_values(turnover, dt, stocks).astype(float)
        volu_row = _panel_values(volume, dt, stocks).astype(float)
        vol_row = _panel_values(volatility, dt, stocks).astype(float)
        up_row = _panel_values(limit_up, dt, stocks).astype(bool)
        down_row = _panel_values(limit_down, dt, stocks).astype(bool)

        _lock_shares(dt)
        sell_plan = np.zeros(len(stocks), dtype=float)
        buy_plan = np.zeros(len(stocks), dtype=float)
        for j, code in enumerate(stocks):
            if not share_ready[j] or frozen[j]:
                continue
            sell_plan[j] = _sell_shares_toward(code, current_shares[j], target_shares[j])
            buy_plan[j] = _buy_shares_toward(code, current_shares[j], target_shares[j])
        sell_plan = _cap_shares(sell_plan, vwap_row, volu_row, turn_row)
        buy_plan = _cap_shares(buy_plan, vwap_row, volu_row, turn_row)

        active = ~frozen
        done = active & share_ready & (sell_plan <= 1e-8) & (buy_plan <= 1e-8)
        # 被参与率截断后仍有缺口的股票不能冻结
        still_gap = active & share_ready & (
            (_sell_gap_left(stocks, current_shares, target_shares) > 1e-8)
            | (_buy_gap_left(stocks, current_shares, target_shares) > 1e-8)
        )
        done &= ~still_gap
        frozen |= done
        active = ~frozen & share_ready

        cannot_trade = (
            sus_row
            | ~np.isfinite(vwap_row)
            | (vwap_row <= 0)
            | ~np.isfinite(turn_row)
            | (turn_row <= 0)
            | ~np.isfinite(volu_row)
            | (volu_row <= 0)
        )
        blocked = active & cannot_trade
        blocked |= active & locked_buy & up_row
        blocked |= active & locked_sell & down_row
        tradable = active & ~blocked

        sell_shares = np.zeros(len(stocks), dtype=float)
        buy_shares = np.zeros(len(stocks), dtype=float)
        sell_mask = tradable & (sell_plan > 1e-8)
        buy_mask = tradable & (buy_plan > 1e-8)
        sell_shares[sell_mask] = sell_plan[sell_mask]
        buy_shares[buy_mask] = buy_plan[buy_mask]
        sell_values = sell_shares * np.where(np.isfinite(vwap_row), vwap_row, 0.0)

        sell_blocked = bool(np.any(blocked & (sell_plan > 1e-8)))
        sell_impact = _participation_impact_array(sell_values, turn_row, vol_row, impact_coef)
        for j in np.flatnonzero(sell_mask):
            shares = float(sell_shares[j])
            value = float(sell_values[j])
            if shares <= 1e-8 or value <= VALUE_TOL:
                continue
            impact = float(sell_impact[j])
            if not np.isfinite(impact):
                blocked[j] = True
                sell_blocked = True
                continue
            cost = value * (SELL_COMMISSION + slippage + impact)
            stock_values[j] -= value
            cash += value - cost
            current_shares[j] = max(current_shares[j] - shares, 0.0)
            if stock_values[j] <= VALUE_TOL or current_shares[j] <= 1e-8:
                stock_values[j] = 0.0
                current_shares[j] = 0.0
            if _sell_shares_toward(stocks[j], current_shares[j], target_shares[j]) <= 1e-8:
                frozen[j] = True
            trade_rows.append(
                {
                    "date": dt,
                    "stock": stocks[j],
                    "side": "SELL",
                    "trade_value": value,
                    "commission": value * SELL_COMMISSION,
                    "slippage_cost": value * slippage,
                    "impact_cost": value * impact,
                    "total_cost": cost,
                    "close": float(vwap_row[j]),
                }
            )

        fitted_buys = _fit_buy_shares_to_cash(
            buy_shares, vwap_row, cash, turn_row, vol_row, slippage, impact_coef, stocks
        )
        scaled_buys = fitted_buys * np.where(np.isfinite(vwap_row), vwap_row, 0.0)
        buy_impact = _participation_impact_array(scaled_buys, turn_row, vol_row, impact_coef)
        for j in np.flatnonzero(buy_mask):
            intended_shares = float(buy_shares[j])
            shares = float(fitted_buys[j])
            value = float(scaled_buys[j])
            if shares > 1e-8 and value > VALUE_TOL:
                impact = float(buy_impact[j])
                cost = value * (BUY_COMMISSION + slippage + impact)
                if value + cost > cash + 1e-4:
                    continue
                stock_values[j] += value
                cash -= value + cost
                current_shares[j] += shares
                trade_rows.append(
                    {
                        "date": dt,
                        "stock": stocks[j],
                        "side": "BUY",
                        "trade_value": value,
                        "commission": value * BUY_COMMISSION,
                        "slippage_cost": value * slippage,
                        "impact_cost": value * impact,
                        "total_cost": cost,
                        "close": float(vwap_row[j]),
                    }
                )
            remain_buy = _buy_shares_toward(stocks[j], current_shares[j], target_shares[j])
            if remain_buy > 1e-8:
                continue
            if sell_blocked and shares + 1e-8 < intended_shares:
                continue
            frozen[j] = True

        if cash < -1e-6:
            raise RuntimeError("成交后现金为负")
        cash = max(cash, 0.0)
        if bool(frozen.all()):
            rebalance_complete = True
            rebalance_complete_date = dt

        stock_values *= _segment_growth(close_row, vwap_row, sus_row)
        cash *= 1.0 + float(cash_return)
        nav = float(stock_values.sum() + cash)
        close_assets[dt] = nav
        close_weights[dt] = _snapshot_weights()
        holding_assets[dt] = nav
        holding_weights[dt] = close_weights[dt]

    end_assets = float(stock_values.sum() + cash)
    end_weights = _weights_from_holdings(pd.Series(stock_values, index=stocks, dtype=float), cash)
    end_weights = end_weights.reindex(weight_columns).fillna(0.0)

    trade_log = pd.DataFrame(trade_rows)
    daily_assets = pd.Series(holding_assets, dtype=float)
    daily_assets.index = pd.DatetimeIndex(daily_assets.index)
    daily_weights = pd.DataFrame.from_dict(holding_weights, orient="index")
    daily_weights.index = pd.DatetimeIndex(daily_weights.index)
    daily_weights = daily_weights.reindex(columns=weight_columns).astype(float)
    eod_assets = pd.Series(close_assets, dtype=float)
    eod_assets.index = pd.DatetimeIndex(eod_assets.index)
    eod_weights = pd.DataFrame.from_dict(close_weights, orient="index")
    eod_weights.index = pd.DatetimeIndex(eod_weights.index)
    eod_weights = eod_weights.reindex(columns=weight_columns).astype(float)

    return BacktestResult(
        end_weights=end_weights,
        end_assets=float(end_assets),
        daily_weights=daily_weights,
        daily_assets=daily_assets,
        start_assets=float(initial_assets),
        period_return=float(end_assets) / float(initial_assets) - 1.0,
        rebalance_complete=rebalance_complete,
        rebalance_complete_date=rebalance_complete_date,
        trade_log=trade_log,
        daily_nav=daily_assets.copy(),
        eod_weights=eod_weights,
        eod_assets=eod_assets,
    )


def _sell_gap_left(stocks, current_shares, target_shares) -> np.ndarray:
    out = np.zeros(len(stocks), dtype=float)
    for j, code in enumerate(stocks):
        out[j] = _sell_shares_toward(code, current_shares[j], target_shares[j])
    return out


def _buy_gap_left(stocks, current_shares, target_shares) -> np.ndarray:
    out = np.zeros(len(stocks), dtype=float)
    for j, code in enumerate(stocks):
        out[j] = _buy_shares_toward(code, current_shares[j], target_shares[j])
    return out
