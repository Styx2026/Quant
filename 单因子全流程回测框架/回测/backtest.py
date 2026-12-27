"""
A 股单期调仓回测。

期初为调仓日 T 收盘（调仓前），期末默认为 T+HORIZON_DAYS 收盘。
include_end_date=False 时，本期做到卖出日前一交易日收盘，卖出日留给下一期。
信号日早于调仓日时，调仓日先把期初持仓计到当日收盘，再按收盘价调仓。
从 T 日起按收盘价尝试调仓；涨停不可买、跌停不可卖、停牌不可交易。
信号日收盘后，用信号日净值和调仓日 preclose 把目标权重锁定为目标股数，再按交易单位四舍五入。
分配后目标股市值加预留资金等于信号日净值，现金不为负。
一只股票完成调仓后冻结持股，后续持仓期不再交易该股票。
尚未完成的股票在后续交易日只按原方向补剩余股数，并按每日实际持仓计收益。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# 沪深 A 股手续费。主板、创业板、科创板这几项相同。
# 券商佣金取常见的万 2.5，其中已经包含经手费 0.00341% 和证管费 0.002%。
# 过户费 0.001% 按沪市在佣金外单列。深市过户费通常含在佣金报价里，同样报万 2.5 时买入少 0.1bp。
# 印花税只在卖出收取，费率是法定 0.1% 减半后的 0.05%。
# 每笔佣金不足 5 元按 5 元。本回测按权重/金额计费，不按委托笔数收这 5 元。
BROKER_COMMISSION = 0.00025
TRANSFER_FEE = 0.00001
STAMP_TAX = 0.0005
BUY_COMMISSION = BROKER_COMMISSION + TRANSFER_FEE
SELL_COMMISSION = BUY_COMMISSION + STAMP_TAX

CASH_KEY = "CASH"
DEFAULT_IMPACT_COEF = 1.0
WEIGHT_TOL = 1e-8
VALUE_TOL = 1e-6


@dataclass
class BacktestResult:
    """单期回测结果。主输出为期末权重、期末总资产，以及持仓期每日权重与每日总资产。"""

    end_weights: pd.Series
    end_assets: float
    daily_weights: pd.DataFrame
    daily_assets: pd.Series
    start_assets: float
    period_return: float
    rebalance_complete: bool
    rebalance_complete_date: pd.Timestamp | None
    trade_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily_nav: pd.Series = field(default_factory=pd.Series)
    eod_weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    eod_assets: pd.Series = field(default_factory=pd.Series)

    def to_dict(self) -> dict[str, Any]:
        daily_weights = {
            str(pd.Timestamp(dt).date()): {str(k): float(v) for k, v in row.items()}
            for dt, row in self.daily_weights.iterrows()
        }
        daily_assets = {
            str(pd.Timestamp(dt).date()): float(v) for dt, v in self.daily_assets.items()
        }
        return {
            "end_weights": {str(k): float(v) for k, v in self.end_weights.items()},
            "end_assets": float(self.end_assets),
            "daily_weights": daily_weights,
            "daily_assets": daily_assets,
            "start_assets": float(self.start_assets),
            "period_return": float(self.period_return),
            "rebalance_complete": bool(self.rebalance_complete),
            "rebalance_complete_date": (
                None
                if self.rebalance_complete_date is None
                else str(pd.Timestamp(self.rebalance_complete_date).date())
            ),
        }


def _as_timestamp_index(index: Sequence[Any]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(index)).normalize()


_PANEL_CACHE: dict[tuple[str, int], object] = {}


def _panel_already_ready(df: pd.DataFrame) -> bool:
    if not isinstance(df.index, pd.DatetimeIndex):
        return False
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        return False
    if df.columns.has_duplicates:
        return False
    return all(isinstance(col, str) for col in df.columns)


def _normalize_panel(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} 必须是 pandas.DataFrame，index 为日期，columns 为股票代码")
    if _panel_already_ready(df):
        return df
    key = ("norm", name, id(df), int(len(df)), int(df.shape[1]))
    cached = _PANEL_CACHE.get(key)
    if cached is not None:
        return cached
    out = df.copy()
    out.index = _as_timestamp_index(out.index)
    out.columns = [str(c) for c in out.columns]
    if out.index.has_duplicates:
        raise ValueError(f"{name} 存在重复日期")
    if out.columns.has_duplicates:
        raise ValueError(f"{name} 存在重复股票代码")
    out = out.sort_index()
    _PANEL_CACHE[key] = out
    return out


def _panel_row(panel: pd.DataFrame, dt, stocks) -> pd.Series:
    row = panel.loc[dt]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.reindex(stocks)


def _normalize_weights(weights: Mapping[str, float] | pd.Series, name: str) -> pd.Series:
    series = pd.Series(weights, dtype=float)
    series.index = [str(i) for i in series.index]
    if CASH_KEY not in series.index:
        raise ValueError(f"{name} 必须包含现金权重，键名为 '{CASH_KEY}'")
    if series.isna().any():
        raise ValueError(f"{name} 含有缺失值")
    if (series < -WEIGHT_TOL).any():
        raise ValueError(f"{name} 不允许负权重（本回测不做空、不加杠杆）")
    total = float(series.sum())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{name} 权重之和必须为 1，当前为 {total:.8f}")
    series = series.clip(lower=0.0)
    series = series / series.sum()
    return series


def _align_limit_status(limit_status: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """将涨跌停标记拆成涨停、跌停两张布尔表。

    约定：1 / '涨停' / 'U' 为涨停；-1 / '跌停' / 'D' 为跌停；0 为正常。
    """
    key = ("limit", id(limit_status), tuple(map(str, limit_status.columns)), len(limit_status))
    cached = _PANEL_CACHE.get(key)
    if cached is not None:
        return cached
    raw = _normalize_panel(limit_status, "limit_status")
    if any(pd.api.types.is_bool_dtype(dtype) for dtype in raw.dtypes):
        raise ValueError(
            "limit_status 需要区分涨停与跌停，不能只给是否涨跌停的布尔值。"
            "请使用 1=涨停、-1=跌停、0=正常。"
        )
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    up = numeric.eq(1.0)
    down = numeric.eq(-1.0)
    unresolved = raw.notna() & numeric.isna()
    if bool(unresolved.to_numpy().any()):
        text = raw.astype(str).apply(lambda col: col.str.strip())
        up = up | text.isin(["涨停", "U", "up", "limit_up"])
        down = down | text.isin(["跌停", "D", "down", "limit_down"])
    both = up & down
    if bool(both.to_numpy().any()):
        bad = both.any(axis=0)
        code = str(bad[bad].index[0])
        raise ValueError(f"limit_status 中股票 {code} 同一天同时被标记为涨停和跌停")
    _PANEL_CACHE[key] = (up, down)
    return up, down


def _to_bool_panel(df: pd.DataFrame, name: str) -> pd.DataFrame:
    key = ("bool", name, id(df), tuple(map(str, df.columns)), len(df))
    cached = _PANEL_CACHE.get(key)
    if cached is not None:
        return cached
    panel = _normalize_panel(df, name)
    if all(pd.api.types.is_bool_dtype(dtype) for dtype in panel.dtypes):
        out = panel.fillna(False).astype(bool)
    else:
        numeric = panel.apply(pd.to_numeric, errors="coerce")
        out = numeric.fillna(0).ne(0)
        unresolved = panel.notna() & numeric.isna()
        if bool(unresolved.to_numpy().any()):
            text = panel.astype(str).apply(lambda col: col.str.strip().str.lower())
            out = out | text.isin(["true", "t", "yes", "y", "停牌"])
    _PANEL_CACHE[key] = out
    return out


def _participation_impact(
    trade_value: float,
    turnover: float,
    volatility: float,
    impact_coef: float,
) -> float:
    """平方根冲击：impact_coef * 日波动率 * sqrt(|成交金额| / 当日成交额)。"""
    return float(_participation_impact_array(
        np.asarray([trade_value], dtype=float),
        np.asarray([turnover], dtype=float),
        np.asarray([volatility], dtype=float),
        impact_coef,
    )[0])


def _participation_impact_array(
    trade_value: np.ndarray,
    turnover: np.ndarray,
    volatility: np.ndarray,
    impact_coef: float,
) -> np.ndarray:
    """按股票计算平方根冲击。规则与单笔冲击相同。"""
    value = np.asarray(trade_value, dtype=float)
    turn = np.asarray(turnover, dtype=float)
    vol = np.asarray(volatility, dtype=float)
    impact = np.zeros(value.shape, dtype=float)
    active = value > 0
    bad_turn = active & (~np.isfinite(turn) | (turn <= 0))
    impact[bad_turn] = np.inf
    priced = active & ~bad_turn
    vol_used = np.where(np.isfinite(vol) & (vol >= 0), vol, 0.0)
    impact[priced] = impact_coef * vol_used[priced] * np.sqrt(value[priced] / turn[priced])
    return impact


def _buy_cash_needed_array(
    buy_values: np.ndarray,
    turnover: np.ndarray,
    volatility: np.ndarray,
    slippage: float,
    impact_coef: float,
) -> float:
    values = np.asarray(buy_values, dtype=float)
    active = values > VALUE_TOL
    if not np.any(active):
        return 0.0
    impact = _participation_impact_array(values, turnover, volatility, impact_coef)
    if not np.all(np.isfinite(impact[active])):
        return np.inf
    cost_rate = BUY_COMMISSION + slippage + impact
    return float(np.sum(values[active] * (1.0 + cost_rate[active])))


def _scale_buys_to_cash_array(
    buy_values: np.ndarray,
    cash: float,
    turnover: np.ndarray,
    volatility: np.ndarray,
    slippage: float,
    impact_coef: float,
) -> np.ndarray:
    values = np.asarray(buy_values, dtype=float).copy()
    if values.size == 0 or not np.any(values > VALUE_TOL):
        return np.zeros_like(values)
    need = _buy_cash_needed_array(values, turnover, volatility, slippage, impact_coef)
    if need <= cash + VALUE_TOL:
        return values
    if cash <= VALUE_TOL:
        return np.zeros_like(values)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        need_mid = _buy_cash_needed_array(values * mid, turnover, volatility, slippage, impact_coef)
        if need_mid <= cash:
            lo = mid
        else:
            hi = mid
    return values * lo


def _panel_values(panel: pd.DataFrame, dt, stocks: list[str]) -> np.ndarray:
    row = panel.loc[dt]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.reindex(stocks).to_numpy()


def _reference_close(close: pd.DataFrame, dt, stocks: list[str]) -> np.ndarray:
    """调仓日收盘价；当日无效时，回退到调仓日及之前最近一个有效收盘价。"""
    hist = close.loc[:dt, stocks].apply(pd.to_numeric, errors="coerce")
    hist = hist.where(hist > 0)
    return hist.ffill().iloc[-1].to_numpy(dtype=float)


def _nav_on_signal_date(
    stock_values: np.ndarray,
    cash: float,
    returns: pd.DataFrame,
    suspended: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    signal_date: pd.Timestamp,
    trade_date: pd.Timestamp,
    stocks: list[str],
    cash_return: float,
) -> float:
    """从调仓日成交前的持仓回推信号日收盘净值。假定这两日之间没有成交。"""
    values = np.asarray(stock_values, dtype=float).copy()
    cash_now = float(cash)
    trade_loc = int(calendar.get_loc(trade_date))
    signal_loc = int(calendar.get_loc(signal_date))
    for loc in range(trade_loc, signal_loc, -1):
        dt = calendar[loc]
        ret_row = _panel_values(returns, dt, stocks).astype(float)
        sus_row = _panel_values(suspended, dt, stocks).astype(bool)
        growth = np.where(sus_row | ~np.isfinite(ret_row), 1.0, 1.0 + ret_row)
        if np.any(growth == 0):
            raise RuntimeError(f"{pd.Timestamp(dt).date()} 收益增长因子为 0，无法回推信号日净值")
        values = values / growth
        cash_now = cash_now / (1.0 + float(cash_return))
    nav = float(cash_now + values.sum())
    if nav <= 0:
        raise RuntimeError("回推得到的信号日净值非正")
    return nav


def _code_digits(code: str) -> str:
    return "".join(ch for ch in str(code) if ch.isdigit())


def _is_star_board(code: str) -> bool:
    return _code_digits(code).startswith(("688", "689"))


def _board_lot(code: str) -> float:
    """主板、创业板一手 100 股。科创板超过 200 股后可以按 1 股递增。"""
    return 1.0 if _is_star_board(code) else 100.0


def _round_half_up(value: float) -> int:
    return int(np.floor(float(value) + 0.5))


def _round_target_shares(raw_shares: float, code: str) -> float:
    """把理论目标股数按交易单位四舍五入。"""
    raw = float(raw_shares)
    if not np.isfinite(raw) or raw <= 0:
        return 0.0
    if _is_star_board(code):
        rounded = float(_round_half_up(raw))
        if rounded < 200:
            return 200.0 if raw >= 100.0 else 0.0
        return rounded
    lots = _round_half_up(raw / 100.0)
    return float(max(lots, 0) * 100)


def _lot_reduce_step(code: str, shares: float) -> float:
    if shares <= 0:
        return 0.0
    if _is_star_board(code):
        return float(shares) if shares < 200 else 1.0
    return 100.0 if shares >= 100 else float(shares)


def _clean_share_count(shares: float) -> float:
    value = float(shares)
    nearest = float(np.round(value))
    if abs(value - nearest) <= 1e-6:
        return nearest
    return value


def _sell_shares_toward(code: str, current: float, target: float) -> float:
    """按交易单位计算可卖股数。清仓和零股余额允许一次性卖出。"""
    current = _clean_share_count(max(float(current), 0.0))
    target = max(float(target), 0.0)
    if current <= target + 1e-8:
        return 0.0
    if target <= 1e-8:
        return current
    if _is_star_board(code):
        sell = float(np.floor(current - target + 1e-8))
        remain = current - sell
        if 0 < remain < 200:
            if target < 200:
                return current
            sell = max(current - max(target, 200.0), 0.0)
        return float(min(max(sell, 0.0), current))

    lot = 100.0
    whole = np.floor(current / lot + 1e-8) * lot
    odd = current - whole
    sell = 0.0
    remain = current
    if odd > 1e-8 and remain - odd + 1e-8 >= target:
        sell += odd
        remain -= odd
    lots = np.floor((remain - target) / lot + 1e-8)
    sell += max(lots, 0.0) * lot
    return float(min(max(sell, 0.0), current))


def _buy_shares_toward(code: str, current: float, target: float) -> float:
    """按交易单位计算可买股数。不足一手的缺口先留下。"""
    current = _clean_share_count(max(float(current), 0.0))
    target = max(float(target), 0.0)
    need = target - current
    if need <= 1e-8:
        return 0.0
    if _is_star_board(code):
        buy = float(np.floor(need + 1e-8))
        if current <= 1e-8:
            return buy if buy >= 200 else 0.0
        if current < 200:
            return buy if current + buy >= 200 else 0.0
        return buy
    return float(np.floor(need / 100.0 + 1e-8) * 100.0)


def _fit_buy_shares_to_cash(
    buy_shares: np.ndarray,
    close_row: np.ndarray,
    cash: float,
    turnover: np.ndarray,
    volatility: np.ndarray,
    slippage: float,
    impact_coef: float,
    codes: Sequence[str],
) -> np.ndarray:
    """现金不够时按交易单位减少买单，保证买入后现金不为负。"""
    shares = np.asarray(buy_shares, dtype=float).copy()
    px = np.asarray(close_row, dtype=float)
    values = shares * px
    need = _buy_cash_needed_array(values, turnover, volatility, slippage, impact_coef)
    if need > cash + 1e-8 and need > 0:
        scale = max(cash, 0.0) / need
        for j, code in enumerate(codes):
            if shares[j] <= 0:
                continue
            scaled = shares[j] * scale
            if _is_star_board(code):
                scaled = float(np.floor(scaled + 1e-8))
                shares[j] = scaled if scaled >= 200 or scaled <= 0 else 0.0
            else:
                shares[j] = float(np.floor(scaled / 100.0 + 1e-8) * 100.0)
        values = shares * px
        need = _buy_cash_needed_array(values, turnover, volatility, slippage, impact_coef)
    guard = 0
    max_guard = len(codes) * 8 + 32
    while need > cash + 1e-8 and guard < max_guard:
        guard += 1
        active = np.flatnonzero(shares > 0)
        if active.size == 0:
            break
        # 先减当前买单金额最大的股票，每次减少一个交易单位
        j = int(active[np.argmax(values[active])])
        step = _board_lot(codes[j])
        if _is_star_board(codes[j]) and shares[j] <= 200:
            shares[j] = 0.0
        else:
            shares[j] = max(shares[j] - step, 0.0)
            if _is_star_board(codes[j]) and 0 < shares[j] < 200:
                shares[j] = 0.0
        values = shares * px
        need = _buy_cash_needed_array(values, turnover, volatility, slippage, impact_coef)
    if need > cash + 1e-6:
        return np.zeros_like(shares)
    return shares


def _allocate_lot_targets(
    raw_shares: np.ndarray,
    lock_price: np.ndarray,
    codes: Sequence[str],
    locked_mask: np.ndarray,
    reserved_value: float,
    signal_nav: float,
) -> tuple[np.ndarray, float]:
    """四舍五入到交易单位，并在现金不够时减持，使分配后总资产等于信号日净值。"""
    target = np.zeros(len(codes), dtype=float)
    raw = np.asarray(raw_shares, dtype=float)
    price = np.asarray(lock_price, dtype=float)
    locked = np.asarray(locked_mask, dtype=bool)
    for i, code in enumerate(codes):
        if not locked[i]:
            continue
        target[i] = _round_target_shares(raw[i], code)

    def _cash_left(shares: np.ndarray) -> float:
        allocated = float(np.sum(shares[locked] * price[locked]))
        return float(signal_nav) - allocated - float(reserved_value)

    cash_left = _cash_left(target)
    guard = 0
    max_guard = int(np.nansum(np.maximum(target, 0.0))) + len(codes) + 8
    while cash_left < -1e-8 and guard < max_guard:
        guard += 1
        best = -1
        best_score = -np.inf
        for i, code in enumerate(codes):
            if not locked[i] or target[i] <= 0 or not np.isfinite(price[i]) or price[i] <= 0:
                continue
            step = _lot_reduce_step(code, target[i])
            if step <= 0:
                continue
            # 优先减掉四舍五入时加得最多的股票
            score = (target[i] - raw[i]) * price[i]
            if score > best_score:
                best_score = score
                best = i
        if best < 0:
            break
        step = _lot_reduce_step(codes[best], target[best])
        target[best] = max(target[best] - step, 0.0)
        if _is_star_board(codes[best]) and 0 < target[best] < 200:
            target[best] = 0.0
        cash_left = _cash_left(target)
    if cash_left < -1e-6:
        raise RuntimeError("按交易单位分配后现金仍为负，无法保持总资产守恒")
    cash_left = max(cash_left, 0.0)
    allocated = float(np.sum(target[locked] * price[locked]))
    if abs(allocated + float(reserved_value) + cash_left - float(signal_nav)) > 1e-4:
        raise RuntimeError("按交易单位分配后总资产不守恒")
    return target, cash_left


def _weights_from_holdings(stock_values: pd.Series, cash: float) -> pd.Series:
    total = float(stock_values.sum() + cash)
    if total <= 0:
        raise RuntimeError("总资产非正，无法计算权重")
    weights = stock_values / total
    weights[CASH_KEY] = cash / total
    return weights.astype(float)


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
    include_end_date: bool = True,
) -> BacktestResult:
    """运行单期调仓回测。

    参数
    ----
    close : 每日收盘价，index 为交易日，columns 为股票代码
    returns : 每日收益率（简单收益，小数），与 close 对齐
    turnover : 每日成交额，与 close 对齐
    volatility : 过去 20 个交易日波动率（包含当日），建议为日收益率标准差
    limit_status : 收盘涨跌停，1=涨停，-1=跌停，0=正常
    suspended : 是否停牌
    rebalance_date : 调仓日 T
    horizon_days : 持仓天数 HORIZON_DAYS
    initial_weights : 期初权重，必须含 CASH
    initial_assets : 期初总资产
    target_weights : 目标权重，必须含 CASH
    slippage : 滑点费率（买卖双边均按该费率）
    impact_coef : 冲击成本系数，默认 1.0
    cash_return : 现金日收益率，默认 0
    signal_date : 信号日。省略时等于调仓日
    signal_nav : 信号日收盘净值。省略时，若信号日等于调仓日则用 initial_assets，否则按收益回推
    preclose : 每日前收盘价。目标股数用调仓日 preclose 锁定，再按交易单位四舍五入。省略时用前一日收盘价代替
    include_end_date : 默认 True，本期做到卖出日收盘。False 时做到卖出日前一交易日收盘，卖出日留给下一期
    """
    if horizon_days < 1:
        raise ValueError("HORIZON_DAYS 必须为正整数")
    if initial_assets <= 0:
        raise ValueError("期初总资产必须为正")
    if slippage < 0:
        raise ValueError("滑点不能为负")
    if impact_coef < 0:
        raise ValueError("冲击成本系数不能为负")

    close = _normalize_panel(close, "close")
    if preclose is None:
        preclose = close.shift(1)
        preclose.iloc[0] = close.iloc[0]
    else:
        preclose = _normalize_panel(preclose, "preclose")
    returns = _normalize_panel(returns, "returns")
    turnover = _normalize_panel(turnover, "turnover")
    volatility = _normalize_panel(volatility, "volatility")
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
        "volatility": volatility,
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
    # 信号日早于调仓日时，期初持仓停在信号日收盘，调仓日要先计入当日收益再交易。
    apply_rebalance_day_return = s0 < t0

    for name, panel in panels.items():
        missing_dates = [d for d in period_dates if d not in panel.index]
        if missing_dates:
            raise ValueError(f"{name} 缺少区间内日期: {[str(d.date()) for d in missing_dates]}")

    stock_values = np.array([float(init_w.get(s, 0.0)) * float(initial_assets) for s in stocks], dtype=float)
    cash = float(init_w[CASH_KEY]) * float(initial_assets)
    target_stock = np.array([float(tgt_w.get(s, 0.0)) for s in stocks], dtype=float)
    # 信号日收盘后锁定目标股数。调仓日 preclose 已反映隔夜除权，盘中下单时也已经知道。
    # 调仓日还没有有效价格的股票，等之后出现有效 preclose 和收盘价再锁定，期间不能交易。
    if signal_nav is None:
        if s0 == t0:
            signal_nav = float(initial_assets)
        else:
            signal_nav = _nav_on_signal_date(
                stock_values,
                cash,
                returns,
                suspended,
                calendar,
                s0,
                t0,
                stocks,
                cash_return,
            )
    signal_nav = float(signal_nav)
    if not np.isfinite(signal_nav) or signal_nav <= 0:
        raise ValueError("信号日收盘净值必须为正")
    ref_close = np.full(len(stocks), np.nan)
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
        close_now = _panel_values(close, dt, stocks).astype(float)
        preclose_now = _panel_values(preclose, dt, stocks).astype(float)
        price_now = np.where(np.isfinite(close_now) & (close_now > 0), close_now, preclose_now)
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
        ref_close[ready_now] = price_now[ready_now]
        lock_price[ready_now] = lock_now[ready_now]
        current_shares[ready_now] = stock_values[ready_now] / price_now[ready_now]
        raw_target_shares[ready_now] = target_stock[ready_now] * signal_nav / lock_now[ready_now]
        share_ready[ready_now] = True
        reserved = float(np.sum(target_stock[~share_ready]) * signal_nav)
        reserved += float(np.sum(target_shares[already_locked] * lock_price[already_locked]))
        allocated_targets, _cash_left = _allocate_lot_targets(
            raw_target_shares,
            lock_price,
            stocks,
            ready_now,
            reserved,
            signal_nav,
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

    def _snapshot_weights() -> pd.Series:
        values = pd.Series(stock_values, index=stocks, dtype=float)
        return _weights_from_holdings(values, cash).reindex(weight_columns).fillna(0.0)

    for i, dt in enumerate(period_dates):
        if i > 0 or apply_rebalance_day_return:
            ret_row = _panel_values(returns, dt, stocks).astype(float)
            sus_row = _panel_values(suspended, dt, stocks).astype(bool)
            growth = np.where(sus_row | ~np.isfinite(ret_row), 1.0, 1.0 + ret_row)
            stock_values *= growth
            cash *= 1.0 + float(cash_return)

        nav = float(stock_values.sum() + cash)

        if bool(frozen.all()):
            rebalance_complete = True
            close_assets[dt] = nav
            close_weights[dt] = _snapshot_weights()
            if i > 0:
                holding_assets[dt] = nav
                holding_weights[dt] = close_weights[dt]
            continue

        close_row = _panel_values(close, dt, stocks).astype(float)
        turn_row = _panel_values(turnover, dt, stocks).astype(float)
        vol_row = _panel_values(volatility, dt, stocks).astype(float)
        up_row = _panel_values(limit_up, dt, stocks).astype(bool)
        down_row = _panel_values(limit_down, dt, stocks).astype(bool)
        sus_row = _panel_values(suspended, dt, stocks).astype(bool)

        _lock_shares(dt)
        px = np.where(np.isfinite(close_row) & (close_row > 0), close_row, ref_close)
        sell_plan = np.zeros(len(stocks), dtype=float)
        buy_plan = np.zeros(len(stocks), dtype=float)
        for j, code in enumerate(stocks):
            if not share_ready[j] or frozen[j]:
                continue
            sell_plan[j] = _sell_shares_toward(code, current_shares[j], target_shares[j])
            buy_plan[j] = _buy_shares_toward(code, current_shares[j], target_shares[j])
        active = ~frozen
        done = active & share_ready & (sell_plan <= 1e-8) & (buy_plan <= 1e-8)
        frozen |= done
        active = ~frozen & share_ready

        cannot_trade = sus_row | ~np.isfinite(close_row) | (close_row <= 0) | ~np.isfinite(turn_row) | (turn_row <= 0)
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
        sell_values = sell_shares * np.where(np.isfinite(close_row), close_row, 0.0)
        buy_values = buy_shares * np.where(np.isfinite(close_row), close_row, 0.0)

        sell_blocked = bool(np.any(blocked & (sell_plan > 1e-8)))
        sell_impact = _participation_impact_array(sell_values, turn_row, vol_row, impact_coef)
        for j in np.flatnonzero(sell_mask):
            shares = float(sell_shares[j])
            value = float(sell_values[j])
            if shares <= 1e-8 or value <= VALUE_TOL:
                frozen[j] = True
                continue
            impact = float(sell_impact[j])
            if not np.isfinite(impact):
                blocked[j] = True
                sell_blocked = True
                continue
            cost_rate = SELL_COMMISSION + slippage + impact
            cost = value * cost_rate
            stock_values[j] -= value
            cash += value - cost
            current_shares[j] = max(current_shares[j] - shares, 0.0)
            if stock_values[j] <= VALUE_TOL or current_shares[j] <= 1e-8:
                stock_values[j] = 0.0
                current_shares[j] = 0.0
            remain_sell = _sell_shares_toward(stocks[j], current_shares[j], target_shares[j])
            if remain_sell <= 1e-8 or stock_values[j] <= VALUE_TOL:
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
                    "close": float(close_row[j]),
                }
            )

        # 现金不足时按交易单位压缩买单。卖出被市场约束挡住时，未买满的股票继续留到后续交易日；
        # 若只是交易成本占用现金，则按当日可支付股数完成买入，并冻结这些股票。
        fitted_buys = _fit_buy_shares_to_cash(
            buy_shares, close_row, cash, turn_row, vol_row, slippage, impact_coef, stocks
        )
        scaled_buys = fitted_buys * np.where(np.isfinite(close_row), close_row, 0.0)
        buy_impact = _participation_impact_array(scaled_buys, turn_row, vol_row, impact_coef)

        for j in np.flatnonzero(buy_mask):
            intended_shares = float(buy_shares[j])
            shares = float(fitted_buys[j])
            value = float(scaled_buys[j])
            if shares > 1e-8 and value > VALUE_TOL:
                impact = float(buy_impact[j])
                cost_rate = BUY_COMMISSION + slippage + impact
                cost = value * cost_rate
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
                        "close": float(close_row[j]),
                    }
                )
            remain_buy = _buy_shares_toward(stocks[j], current_shares[j], target_shares[j])
            if sell_blocked and remain_buy > 1e-8:
                continue
            if sell_blocked and shares + 1e-8 < intended_shares:
                continue
            frozen[j] = True

        if cash < -1e-6:
            raise RuntimeError("成交后现金为负")
        cash = max(cash, 0.0)

        # 全部股票都已完成并冻结后，本持仓期不再交易。冻结的是持股数量，权重随涨跌变化。
        if bool(frozen.all()):
            rebalance_complete = True
            rebalance_complete_date = dt

        # 每日收盘权重含调仓日 T，供下一交易日归因使用（T 日收益对 T-1 持仓，T+1 日收益对 T 收盘持仓）。
        nav = float(stock_values.sum() + cash)
        close_assets[dt] = nav
        close_weights[dt] = _snapshot_weights()

        # 持仓期不含调仓日 T。每日快照取当日收盘：先计入当日收益，若仍在续调仓则再计入当日成交。
        if i > 0:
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
        end_assets=end_assets,
        daily_weights=daily_weights,
        daily_assets=daily_assets,
        start_assets=float(initial_assets),
        period_return=end_assets / float(initial_assets) - 1.0,
        rebalance_complete=rebalance_complete,
        rebalance_complete_date=rebalance_complete_date,
        trade_log=trade_log,
        daily_nav=daily_assets.copy(),
        eod_weights=eod_weights,
        eod_assets=eod_assets,
    )


def load_panel_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col)


def load_weights_file(path: str | Path) -> pd.Series:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return pd.Series(data, dtype=float)
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"权重文件至少两列: {path}")
    key_col, val_col = df.columns[0], df.columns[1]
    return pd.Series(df[val_col].values, index=df[key_col].astype(str), dtype=float)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A 股单期调仓回测")
    parser.add_argument("--data-dir", required=True, help="行情目录，需包含 close/returns/turnover/volatility/limit_status/suspended.csv")
    parser.add_argument("--rebalance-date", required=True, help="调仓日 T，例如 2024-01-02")
    parser.add_argument("--signal-date", default="", help="信号日。省略时等于调仓日")
    parser.add_argument("--signal-nav", type=float, default=None, help="信号日收盘净值。省略时由回测回推")
    parser.add_argument("--horizon-days", type=int, required=True, help="持仓天数 HORIZON_DAYS")
    parser.add_argument("--initial-assets", type=float, required=True, help="期初总资产")
    parser.add_argument("--slippage", type=float, required=True, help="滑点费率，例如 0.0005")
    parser.add_argument("--initial-weights", required=True, help="期初权重 csv/json，必须含 CASH")
    parser.add_argument("--target-weights", required=True, help="目标权重 csv/json，必须含 CASH")
    parser.add_argument("--impact-coef", type=float, default=DEFAULT_IMPACT_COEF, help="冲击成本系数，默认 1.0")
    parser.add_argument("--output", default="", help="可选，将结果写入 json")
    return parser


def main(argv: Sequence[str] | None = None) -> BacktestResult:
    args = _build_arg_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    preclose_path = data_dir / "preclose.csv"
    result = run_backtest(
        close=load_panel_csv(data_dir / "close.csv"),
        returns=load_panel_csv(data_dir / "returns.csv"),
        turnover=load_panel_csv(data_dir / "turnover.csv"),
        volatility=load_panel_csv(data_dir / "volatility.csv"),
        limit_status=load_panel_csv(data_dir / "limit_status.csv"),
        suspended=load_panel_csv(data_dir / "suspended.csv"),
        preclose=load_panel_csv(preclose_path) if preclose_path.exists() else None,
        rebalance_date=args.rebalance_date,
        signal_date=args.signal_date or None,
        signal_nav=args.signal_nav,
        horizon_days=args.horizon_days,
        initial_weights=load_weights_file(args.initial_weights),
        initial_assets=args.initial_assets,
        target_weights=load_weights_file(args.target_weights),
        slippage=args.slippage,
        impact_coef=args.impact_coef,
    )
    payload = result.to_dict()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
