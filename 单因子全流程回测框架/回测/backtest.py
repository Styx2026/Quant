"""
A 股单期调仓回测。

期初为调仓日 T 收盘（调仓前），期末为 T+HORIZON_DAYS 收盘。
从 T 日起按收盘价尝试调仓；涨停不可买、跌停不可卖、停牌不可交易。
一只股票完成调仓后冻结持股，后续持仓期不再交易该股票。
尚未完成的股票在后续交易日继续调仓，并按每日实际持仓计收益。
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


def _normalize_panel(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} 必须是 pandas.DataFrame，index 为日期，columns 为股票代码")
    out = df.copy()
    out.index = _as_timestamp_index(out.index)
    out.columns = [str(c) for c in out.columns]
    if out.index.has_duplicates:
        raise ValueError(f"{name} 存在重复日期")
    if out.columns.has_duplicates:
        raise ValueError(f"{name} 存在重复股票代码")
    return out.sort_index()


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


_PANEL_CACHE: dict[tuple[str, int], object] = {}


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
    if trade_value <= 0:
        return 0.0
    if not np.isfinite(turnover) or turnover <= 0:
        return np.inf
    if not np.isfinite(volatility) or volatility < 0:
        volatility = 0.0
    participation = trade_value / turnover
    return float(impact_coef * volatility * np.sqrt(participation))


def _buy_cash_needed(
    buy_values: dict[str, float],
    turnover_row: pd.Series,
    vol_row: pd.Series,
    slippage: float,
    impact_coef: float,
) -> float:
    need = 0.0
    for stock, value in buy_values.items():
        if value <= VALUE_TOL:
            continue
        impact = _participation_impact(
            value, float(turnover_row.get(stock, np.nan)), float(vol_row.get(stock, np.nan)), impact_coef
        )
        if not np.isfinite(impact):
            return np.inf
        need += value * (1.0 + BUY_COMMISSION + slippage + impact)
    return need


def _scale_buys_to_cash(
    buy_values: dict[str, float],
    cash: float,
    turnover_row: pd.Series,
    vol_row: pd.Series,
    slippage: float,
    impact_coef: float,
) -> dict[str, float]:
    if not buy_values:
        return {}
    need = _buy_cash_needed(buy_values, turnover_row, vol_row, slippage, impact_coef)
    if need <= cash + VALUE_TOL:
        return buy_values
    if cash <= VALUE_TOL:
        return {k: 0.0 for k in buy_values}

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        scaled = {k: v * mid for k, v in buy_values.items()}
        need_mid = _buy_cash_needed(scaled, turnover_row, vol_row, slippage, impact_coef)
        if need_mid <= cash:
            lo = mid
        else:
            hi = mid
    return {k: v * lo for k, v in buy_values.items()}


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
) -> BacktestResult:
    """运行单期调仓回测。

    参数
    ----
    close : 每日收盘价，index 为交易日，columns 为股票代码
    returns : 每日收益率（简单收益，小数），与 close 对齐
    turnover : 每日成交额，与 close 对齐
    volatility : 过去 20 个交易日波动率（不含当日），建议为日收益率标准差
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
    returns = _normalize_panel(returns, "returns")
    turnover = _normalize_panel(turnover, "turnover")
    volatility = _normalize_panel(volatility, "volatility")
    limit_up, limit_down = _align_limit_status(limit_status)
    suspended = _to_bool_panel(suspended, "suspended")

    init_w = _normalize_weights(initial_weights, "initial_weights")
    tgt_w = _normalize_weights(target_weights, "target_weights")

    stocks = sorted(set(init_w.index).union(tgt_w.index) - {CASH_KEY})
    if not stocks:
        raise ValueError("权重中没有股票")

    panels = {
        "close": close,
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
    t_loc = int(calendar.get_loc(t0))
    end_loc = t_loc + int(horizon_days)
    if end_loc >= len(calendar):
        raise ValueError(
            f"交易日历不足以覆盖 T+{horizon_days}：T={t0.date()}，日历末日={calendar[-1].date()}"
        )
    period_dates = calendar[t_loc : end_loc + 1]
    end_date = period_dates[-1]

    for name, panel in panels.items():
        missing_dates = [d for d in period_dates if d not in panel.index]
        if missing_dates:
            raise ValueError(f"{name} 缺少区间内日期: {[str(d.date()) for d in missing_dates]}")

    stock_values = pd.Series(0.0, index=stocks, dtype=float)
    for s in stocks:
        stock_values[s] = float(init_w.get(s, 0.0)) * float(initial_assets)
    cash = float(init_w[CASH_KEY]) * float(initial_assets)
    target_stock = pd.Series({s: float(tgt_w.get(s, 0.0)) for s in stocks}, dtype=float)

    trade_rows: list[dict[str, Any]] = []
    holding_assets: dict[pd.Timestamp, float] = {}
    holding_weights: dict[pd.Timestamp, pd.Series] = {}
    close_assets: dict[pd.Timestamp, float] = {}
    close_weights: dict[pd.Timestamp, pd.Series] = {}
    rebalance_complete = False
    rebalance_complete_date: pd.Timestamp | None = None
    frozen: set[str] = set()
    weight_columns = list(stocks) + [CASH_KEY]

    for i, dt in enumerate(period_dates):
        if i > 0:
            ret_row = returns.loc[dt, stocks].astype(float)
            sus_row = suspended.loc[dt, stocks]
            for s in stocks:
                r = ret_row[s]
                if bool(sus_row[s]) or not np.isfinite(r):
                    r = 0.0
                stock_values[s] *= 1.0 + float(r)
            cash *= 1.0 + float(cash_return)

        nav = float(stock_values.sum() + cash)

        if len(frozen) == len(stocks):
            rebalance_complete = True
            close_assets[dt] = nav
            close_weights[dt] = _weights_from_holdings(stock_values, cash).reindex(weight_columns).fillna(0.0)
            if i > 0:
                holding_assets[dt] = nav
                holding_weights[dt] = close_weights[dt]
            continue

        close_row = close.loc[dt, stocks].astype(float)
        turn_row = turnover.loc[dt, stocks].astype(float)
        vol_row = volatility.loc[dt, stocks].astype(float)
        up_row = limit_up.loc[dt, stocks]
        down_row = limit_down.loc[dt, stocks]
        sus_row = suspended.loc[dt, stocks]

        target_values = target_stock * nav
        desired = target_values - stock_values

        blocked: set[str] = set()
        sell_values: dict[str, float] = {}
        buy_values: dict[str, float] = {}

        for s in stocks:
            if s in frozen:
                continue
            delta = float(desired[s])
            if abs(delta) <= VALUE_TOL:
                frozen.add(s)
                continue

            cannot_trade = bool(sus_row[s])
            no_price = (not np.isfinite(close_row[s])) or close_row[s] <= 0
            no_turnover = (not np.isfinite(turn_row[s])) or turn_row[s] <= 0
            if cannot_trade or no_price or no_turnover:
                blocked.add(s)
                continue
            if delta > 0 and bool(up_row[s]):
                blocked.add(s)
                continue
            if delta < 0 and bool(down_row[s]):
                blocked.add(s)
                continue

            if delta < 0:
                sell_values[s] = min(-delta, float(stock_values[s]))
            else:
                buy_values[s] = delta

        sell_blocked = any(float(desired[s]) < -VALUE_TOL for s in blocked)
        for s, value in sell_values.items():
            if value <= VALUE_TOL:
                frozen.add(s)
                continue
            impact = _participation_impact(value, float(turn_row[s]), float(vol_row[s]), impact_coef)
            if not np.isfinite(impact):
                blocked.add(s)
                sell_blocked = True
                continue
            cost_rate = SELL_COMMISSION + slippage + impact
            cost = value * cost_rate
            stock_values[s] -= value
            cash += value - cost
            frozen.add(s)
            trade_rows.append(
                {
                    "date": dt,
                    "stock": s,
                    "side": "SELL",
                    "trade_value": value,
                    "commission": value * SELL_COMMISSION,
                    "slippage_cost": value * slippage,
                    "impact_cost": value * impact,
                    "total_cost": cost,
                    "close": float(close_row[s]),
                }
            )

        # 现金不足时压缩买单。卖出被市场约束挡住时，未买满的股票继续留到后续交易日；
        # 若只是交易成本占用现金，则按当日可支付金额完成买入，并冻结这些股票。
        scaled_buys = _scale_buys_to_cash(
            buy_values, cash, turn_row, vol_row, slippage, impact_coef
        )

        for s, intended in buy_values.items():
            value = float(scaled_buys.get(s, 0.0))
            if value > VALUE_TOL:
                impact = _participation_impact(value, float(turn_row[s]), float(vol_row[s]), impact_coef)
                cost_rate = BUY_COMMISSION + slippage + impact
                cost = value * cost_rate
                if value + cost > cash + 1e-4:
                    # 数值误差保护：按剩余现金压缩该笔买入
                    denom = 1.0 + cost_rate
                    value = max(cash / denom, 0.0)
                    cost = value * cost_rate
                stock_values[s] += value
                cash -= value + cost
                trade_rows.append(
                    {
                        "date": dt,
                        "stock": s,
                        "side": "BUY",
                        "trade_value": value,
                        "commission": value * BUY_COMMISSION,
                        "slippage_cost": value * slippage,
                        "impact_cost": value * impact,
                        "total_cost": cost,
                        "close": float(close_row[s]),
                    }
                )
            if sell_blocked and value + VALUE_TOL < float(intended):
                continue
            frozen.add(s)

        cash = max(cash, 0.0)

        # 全部股票都已完成并冻结后，本持仓期不再交易。冻结的是持股数量，权重随涨跌变化。
        if len(frozen) == len(stocks):
            rebalance_complete = True
            rebalance_complete_date = dt

        # 每日收盘权重含调仓日 T，供下一交易日归因使用（T 日收益对 T-1 持仓，T+1 日收益对 T 收盘持仓）。
        nav = float(stock_values.sum() + cash)
        close_assets[dt] = nav
        close_weights[dt] = _weights_from_holdings(stock_values, cash).reindex(weight_columns).fillna(0.0)

        # 持仓期不含调仓日 T。每日快照取当日收盘：先计入当日收益，若仍在续调仓则再计入当日成交。
        if i > 0:
            holding_assets[dt] = nav
            holding_weights[dt] = close_weights[dt]

    end_assets = float(stock_values.sum() + cash)
    end_weights = _weights_from_holdings(stock_values, cash)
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
    result = run_backtest(
        close=load_panel_csv(data_dir / "close.csv"),
        returns=load_panel_csv(data_dir / "returns.csv"),
        turnover=load_panel_csv(data_dir / "turnover.csv"),
        volatility=load_panel_csv(data_dir / "volatility.csv"),
        limit_status=load_panel_csv(data_dir / "limit_status.csv"),
        suspended=load_panel_csv(data_dir / "suspended.csv"),
        rebalance_date=args.rebalance_date,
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
