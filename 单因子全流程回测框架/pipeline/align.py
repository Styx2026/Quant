# -*- coding: utf-8 -*-
"""交易日历、股票代码和宽表对齐。"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from pipeline.schema import MarketData


def constituent_benchmark_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    suspended: pd.DataFrame | None = None,
) -> pd.Series:
    """用前一日成分权重乘以当日含分红个股收益，得到基准日收益。

    个股收益口径与组合相同，使用 close/preclose - 1。停牌或收益缺失记 0。
    样本首日没有前一日权重，收益记 0。
    """
    idx = pd.DatetimeIndex(pd.to_datetime(returns.index)).normalize()
    cols = pd.Index([str(c) for c in returns.columns])
    ret = returns.copy()
    ret.index = idx
    ret.columns = cols
    w = weights.copy()
    w.index = pd.DatetimeIndex(pd.to_datetime(w.index)).normalize()
    w.columns = [str(c) for c in w.columns]
    w = w.reindex(index=idx, columns=cols).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    r = ret.reindex(index=idx, columns=cols).apply(pd.to_numeric, errors="coerce")
    if suspended is not None:
        halt = suspended.copy()
        halt.index = pd.DatetimeIndex(pd.to_datetime(halt.index)).normalize()
        halt.columns = [str(c) for c in halt.columns]
        halt = halt.reindex(index=idx, columns=cols).fillna(False).astype(bool)
        r = r.mask(halt, 0.0)
    r = r.fillna(0.0)
    w_lag = w.shift(1)
    w_sum = w_lag.sum(axis=1).replace(0.0, np.nan)
    out = (w_lag * r).sum(axis=1) / w_sum
    out.iloc[0] = 0.0
    out = out.fillna(0.0).astype(float)
    out.name = "return"
    return out


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].replace("-", "").isdigit():
        text = text[:-2]
    return text


def normalize_calendar(calendar: Sequence) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize().unique().sort_values()
    if len(idx) == 0:
        raise ValueError("交易日历为空")
    return idx


def shift_trading_day(calendar: pd.DatetimeIndex, date, n: int) -> Optional[pd.Timestamp]:
    cal = pd.DatetimeIndex(calendar)
    date = pd.Timestamp(date).normalize()
    pos = int(cal.searchsorted(date, side="left"))
    if pos >= len(cal) or cal[pos] != date:
        pos = int(cal.searchsorted(date, side="right")) - 1
        if pos < 0:
            return None
    target = pos + int(n)
    if target < 0 or target >= len(cal):
        return None
    return pd.Timestamp(cal[target])


def map_to_trading_day(calendar: pd.DatetimeIndex, dates: Sequence) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(calendar).sort_values()
    mapped = []
    for d in dates:
        d = pd.Timestamp(d).normalize()
        pos = int(cal.searchsorted(d, side="right")) - 1
        mapped.append(pd.NaT if pos < 0 else cal[pos])
    return pd.DatetimeIndex(mapped)


def as_panel(obj, calendar: pd.DatetimeIndex, codes: pd.Index, name: str) -> pd.DataFrame:
    if obj is None:
        raise ValueError(f"{name} 不能为空")
    if isinstance(obj, pd.Series):
        raise TypeError(f"{name} 需要宽表 DataFrame，不能是 Series")
    df = obj
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    else:
        df.index = pd.DatetimeIndex(df.index).normalize()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.columns = pd.Index([normalize_code(c) for c in df.columns])
    if not df.index.equals(calendar) or not df.columns.equals(codes):
        df = df.reindex(index=calendar, columns=codes)
    if all(pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes):
        return df.astype("float32", copy=False)
    return df.apply(pd.to_numeric, errors="coerce").astype("float32")


def as_industry(industry, calendar: pd.DatetimeIndex, codes: pd.Index) -> Union[pd.Series, pd.DataFrame]:
    if isinstance(industry, pd.Series):
        s = industry.copy()
        s.index = pd.Index([normalize_code(c) for c in s.index])
        return s.reindex(codes).astype("object")
    df = industry.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    df.columns = pd.Index([normalize_code(c) for c in df.columns])
    return df.reindex(index=calendar, columns=codes)


def as_industry_weights(weights, calendar: pd.DatetimeIndex) -> Union[pd.Series, pd.DataFrame]:
    if isinstance(weights, pd.Series):
        s = pd.to_numeric(weights, errors="coerce")
        s.index = s.index.astype(str)
        return s
    df = weights.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    df.columns = df.columns.astype(str)
    return df.reindex(calendar).apply(pd.to_numeric, errors="coerce")


def industry_on(industry, date: pd.Timestamp) -> pd.Series:
    if isinstance(industry, pd.Series):
        s = industry.copy()
        s.index = s.index.astype(str)
        return s.dropna().astype(str)
    date = pd.Timestamp(date).normalize()
    if date in industry.index:
        row = industry.loc[date]
    else:
        pos = int(industry.index.searchsorted(date, side="right")) - 1
        if pos < 0:
            return pd.Series(dtype=object)
        row = industry.iloc[pos]
    row.index = row.index.astype(str)
    return row.dropna().astype(str)


def industry_weights_on(weights, date: pd.Timestamp) -> pd.Series:
    if isinstance(weights, pd.Series):
        s = pd.to_numeric(weights, errors="coerce").dropna()
        s.index = s.index.astype(str)
    else:
        date = pd.Timestamp(date).normalize()
        if date in weights.index:
            s = weights.loc[date]
        else:
            pos = int(weights.index.searchsorted(date, side="right")) - 1
            if pos < 0:
                raise ValueError(f"{date.date()} 之前没有行业权重")
            s = weights.iloc[pos]
        s.index = s.index.astype(str)
        s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > 0]
    if s.empty:
        raise ValueError(f"{pd.Timestamp(date).date()} 行业权重为空")
    return s / s.sum()


def holding_return_panel(returns: pd.DataFrame, delay: int, horizon: int) -> pd.DataFrame:
    """信号日 T 的持有期收益：买入 T+delay 收盘，卖出 T+delay+horizon 收盘。"""
    if delay < 0 or horizon < 1:
        raise ValueError("delay 必须 >= 0，horizon 必须 >= 1")
    gross = 1.0 + returns
    acc = None
    for step in range(delay + 1, delay + horizon + 1):
        piece = gross.shift(-step)
        acc = piece if acc is None else acc * piece
    return acc - 1.0


def vwap_holding_return_panel(
    close: pd.DataFrame,
    preclose: pd.DataFrame,
    vwap: pd.DataFrame,
    delay: int,
    horizon: int,
) -> pd.DataFrame:
    """信号日 T 的 VWAP 持有期收益：T+delay 按 VWAP 买入，T+delay+horizon 按 VWAP 卖出。

    收益按回测同一套分段计算：买入日下午 close/VWAP，中间交易日 close/preclose，
    卖出日上午 VWAP/preclose。价格无除权缺口时，等于卖出日 VWAP / 买入日 VWAP - 1。
    买入日或卖出日 VWAP 无效时，该股票这一期记为缺失。
    """
    if delay < 0 or horizon < 1:
        raise ValueError("delay 必须 >= 0，horizon 必须 >= 1")
    close = close.astype(float)
    preclose = preclose.reindex(index=close.index, columns=close.columns).astype(float)
    vwap = vwap.reindex(index=close.index, columns=close.columns).astype(float)
    valid_close = np.isfinite(close) & (close > 0)
    valid_preclose = np.isfinite(preclose) & (preclose > 0)
    valid_vwap = np.isfinite(vwap) & (vwap > 0)
    afternoon = (close / vwap).where(valid_close & valid_vwap)
    morning = (vwap / preclose).where(valid_vwap & valid_preclose)
    daily = (close / preclose).where(valid_close & valid_preclose)

    growth = afternoon.shift(-delay)
    for step in range(delay + 1, delay + horizon):
        growth = growth * daily.shift(-step)
    growth = growth * morning.shift(-(delay + horizon))
    return growth - 1.0


def ic_forward_return_panel(data: MarketData, config, horizon: int) -> pd.DataFrame:
    """优化器 IC 使用的持有期收益。尾盘用收盘价，VWAP 用 VWAP。"""
    if str(config.rebalance_mode) != "vwap":
        return holding_return_panel(data.returns, config.delay, horizon)
    if data.vwap is None:
        raise RuntimeError("VWAP 模式计算 IC 需要 vwap")
    preclose = data.preclose
    if preclose is None:
        preclose = data.close.shift(1)
        preclose.iloc[0] = data.close.iloc[0]
    return vwap_holding_return_panel(data.close, preclose, data.vwap, config.delay, horizon)


def slice_calendar(calendar: pd.DatetimeIndex, start=None, end=None) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(calendar)
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start).normalize()]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end).normalize()]
    return cal


def default_sample_split(calendar: pd.DatetimeIndex, decay_frac: float):
    cal = pd.DatetimeIndex(calendar)
    if len(cal) < 20:
        raise ValueError("交易日太少，无法切分半衰期窗口和回测窗口")
    cut = max(10, int(round(len(cal) * decay_frac)))
    cut = min(cut, len(cal) - 10)
    decay_start, decay_end = cal[0], cal[cut - 1]
    backtest_start, backtest_end = cal[cut], cal[-1]
    return decay_start, decay_end, backtest_start, backtest_end


def signal_dates_every(
    calendar: pd.DatetimeIndex,
    start,
    end,
    every: int,
    delay: int,
    horizon: int,
) -> pd.DatetimeIndex:
    """在 [start, end] 内按固定交易日间隔取信号日，并保证卖出日不超过 end。"""
    window = slice_calendar(calendar, start, end)
    if len(window) == 0:
        return pd.DatetimeIndex([])
    last_ok = []
    for dt in window[:: max(int(every), 1)]:
        sell = shift_trading_day(calendar, dt, delay + horizon)
        if sell is None or sell > pd.Timestamp(end).normalize():
            continue
        last_ok.append(dt)
    return pd.DatetimeIndex(last_ok)


def realized_vol(returns: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """过去 lookback 日收益标准差，包含当日。回测冲击成本用这一列。"""
    return returns.rolling(lookback, min_periods=max(5, lookback // 2)).std()


def rolling_amount(turnover: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return turnover.rolling(lookback, min_periods=max(5, lookback // 2)).mean().shift(1)


def align_market_data(data: MarketData) -> MarketData:
    calendar = normalize_calendar(data.calendar if data.calendar is not None else data.returns.index)
    codes = data.codes
    if codes is None:
        codes = pd.Index([normalize_code(c) for c in data.returns.columns])
    else:
        codes = pd.Index([normalize_code(c) for c in codes])
    codes = pd.Index([c for c in codes if c])

    close = as_panel(data.close, calendar, codes, "close")
    data.close = None
    returns = as_panel(data.returns, calendar, codes, "returns")
    data.returns = None
    alpha = as_panel(data.alpha, calendar, codes, "alpha")
    data.alpha = None
    market_cap = as_panel(data.market_cap, calendar, codes, "market_cap")
    data.market_cap = None
    industry = as_industry(data.industry, calendar, codes)
    industry_weights = as_industry_weights(data.industry_weights, calendar)

    def _opt(panel, name):
        if panel is None:
            return None
        return as_panel(panel, calendar, codes, name)

    existing = {}
    for key, value in list(data.existing_factors.items()):
        existing[str(key)] = as_panel(value, calendar, codes, f"factor:{key}")
        data.existing_factors[key] = None
    data.existing_factors = {}
    rf = None
    if data.risk_free is not None:
        rf = pd.Series(data.risk_free).copy()
        rf.index = pd.DatetimeIndex(pd.to_datetime(rf.index)).normalize()
        rf = pd.to_numeric(rf.reindex(calendar), errors="coerce")

    def _index_series(series, name):
        if series is None:
            return None
        out = pd.Series(series).copy()
        out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).normalize()
        out = pd.to_numeric(out, errors="coerce")
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out.reindex(calendar).rename(name)

    return MarketData(
        calendar=calendar,
        close=close,
        returns=returns,
        alpha=alpha,
        market_cap=market_cap,
        industry=industry,
        industry_weights=industry_weights,
        turnover=_opt(data.turnover, "turnover"),
        volume=_opt(data.volume, "volume"),
        shares_outstanding=_opt(data.shares_outstanding, "shares_outstanding"),
        volatility=_opt(data.volatility, "volatility"),
        limit_status=_opt(data.limit_status, "limit_status"),
        suspended=None
        if data.suspended is None
        else data.suspended.reindex(index=calendar, columns=codes),
        preclose=_opt(data.preclose, "preclose"),
        vwap=_opt(data.vwap, "vwap"),
        limit_status_allday=_opt(data.limit_status_allday, "limit_status_allday"),
        benchmark_weight=_opt(data.benchmark_weight, "benchmark_weight"),
        benchmark_close=_index_series(data.benchmark_close, "close"),
        benchmark_return=_index_series(data.benchmark_return, "return"),
        existing_factors=existing,
        risk_free=rf,
        listing_days=_opt(data.listing_days, "listing_days"),
        is_st=None if data.is_st is None else data.is_st.reindex(index=calendar, columns=codes),
        fundamental_descriptors=None
        if not data.fundamental_descriptors
        else {
            str(key): as_panel(value, calendar, codes, f"descriptor:{key}")
            for key, value in data.fundamental_descriptors.items()
        },
        cne5_styles=None
        if not data.cne5_styles
        else {
            str(key): (
                value.reindex(index=calendar, columns=codes)
                if str(key) == "imputed"
                else as_panel(value, calendar, codes, f"cne5:{key}")
            )
            for key, value in data.cne5_styles.items()
        },
        provided_risk=data.provided_risk,
        risk_cache_dir=data.risk_cache_dir,
        codes=codes,
    )
