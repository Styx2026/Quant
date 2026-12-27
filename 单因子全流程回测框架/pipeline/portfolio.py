# -*- coding: utf-8 -*-
"""带约束和成本的多期组合回测。"""

from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from pipeline.align import (
    ic_forward_return_panel,
    industry_on,
    industry_weights_on,
    shift_trading_day,
    signal_dates_every,
)
from pipeline.config import PipelineConfig
from pipeline.imports import backtest_mod, backtest_vwap_mod, optimizer_mod
from pipeline.risk import estimate_risk, prepare_daily_risk_returns
from pipeline.schema import MarketData


CASH_KEY = "CASH"
TRADING_DAYS_PER_YEAR = 252


def _setup_chinese_font() -> None:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams["font.family"] = font_name
            plt.rcParams["font.sans-serif"] = [font_name, "Microsoft YaHei", "SimHei"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def _with_initial_nav(nav: pd.Series) -> pd.Series:
    """净值序列前面补上初始净值 1，对应初始资产。"""
    nav = pd.to_numeric(nav, errors="coerce").dropna()
    if nav.empty:
        return nav
    start = pd.Series([1.0], index=pd.Index(["__initial__"]))
    return pd.concat([start, nav.reset_index(drop=True)])


def _annualized_return(nav: pd.Series) -> float:
    nav = _with_initial_nav(nav)
    if len(nav) < 2 or float(nav.iloc[0]) <= 0:
        return np.nan
    n = len(nav) - 1
    total = float(nav.iloc[-1] / nav.iloc[0])
    if total <= 0 or n <= 0:
        return np.nan
    return total ** (TRADING_DAYS_PER_YEAR / n) - 1.0


def _max_drawdown(nav: pd.Series) -> float:
    nav = _with_initial_nav(nav)
    if nav.empty:
        return np.nan
    peak = nav.cummax()
    return float((nav / peak - 1.0).min())


def _sharpe_ratio(daily_ret: pd.Series, rf: float = 0.0) -> float:
    r = daily_ret.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - rf / TRADING_DAYS_PER_YEAR
    std = float(excess.std(ddof=1))
    if std <= 0:
        return np.nan
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def _tracking_error(port_ret: pd.Series, bench_ret: pd.Series) -> float:
    aligned = pd.concat([port_ret, bench_ret], axis=1, keys=["p", "b"]).dropna()
    if len(aligned) < 2:
        return np.nan
    excess = aligned["p"] - aligned["b"]
    std = float(excess.std(ddof=1))
    if not np.isfinite(std):
        return np.nan
    return std * np.sqrt(TRADING_DAYS_PER_YEAR)


def build_nav_and_performance(
    port_nav: pd.DataFrame,
    bench_nav: pd.DataFrame,
    rf: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    port = port_nav.copy()
    bench = bench_nav.copy()
    port["date"] = pd.to_datetime(port["date"])
    bench["date"] = pd.to_datetime(bench["date"])
    port = port.set_index("date").sort_index()
    bench = bench.set_index("date").sort_index()

    port_ret = pd.to_numeric(port["return"], errors="coerce").fillna(0.0)
    bench_ret = pd.to_numeric(bench["return"], errors="coerce").reindex(port_ret.index).fillna(0.0)
    port_level = (1.0 + port_ret).cumprod()
    bench_level = (1.0 + bench_ret).cumprod()
    relative = port_level / bench_level.replace(0.0, np.nan)
    excess_ret = port_ret - bench_ret

    curve = pd.DataFrame(
        {
            "portfolio_return": port_ret,
            "benchmark_return": bench_ret,
            "excess_return": excess_ret,
            "portfolio_nav": port_level,
            "benchmark_nav": bench_level,
            "relative_nav": relative,
            "portfolio_cum_return": port_level - 1.0,
            "benchmark_cum_return": bench_level - 1.0,
            "geometric_excess": relative - 1.0,
        }
    )
    curve.index.name = "date"

    port_ann = _annualized_return(port_level)
    bench_ann = _annualized_return(bench_level)
    if np.isfinite(port_ann) and np.isfinite(bench_ann) and (1.0 + bench_ann) != 0:
        excess_ann = (1.0 + port_ann) / (1.0 + bench_ann) - 1.0
    else:
        excess_ann = np.nan

    perf = pd.DataFrame(
        [
            {
                "年化收益": port_ann,
                "基准年化收益": bench_ann,
                "年化超额收益": excess_ann,
                "最大回撤": _max_drawdown(port_level),
                "超额最大回撤": _max_drawdown(relative),
                "夏普比": _sharpe_ratio(port_ret, rf=rf),
                "跟踪误差": _tracking_error(port_ret, bench_ret),
                "累计收益": float(port_level.iloc[-1] - 1.0),
                "累计超额收益": float(relative.iloc[-1] - 1.0),
            }
        ],
        index=["组合"],
    )
    return curve, perf


def _round_metric(value, digits: int = 6):
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return np.nan
    return f"{float(number):.{digits}f}"


def annualized_realized_turnover(
    trade_log: pd.DataFrame,
    rebalance_log: pd.DataFrame,
    nav_dates,
    initial_assets: float,
) -> float:
    """实际成交的单边换手：每期买卖金额合计的一半，除以调仓前资产，再按 252 日折年。"""
    nav_index = pd.DatetimeIndex(pd.to_datetime(nav_dates)).normalize()
    n_days = int(len(nav_index))
    if n_days <= 0:
        return np.nan
    reb = rebalance_log.copy()
    if reb.empty or "status" not in reb.columns:
        return np.nan
    reb = reb.loc[reb["status"].astype(str) == "ok"].copy()
    if reb.empty:
        return np.nan
    reb["trade_date"] = pd.to_datetime(reb["trade_date"])
    reb["sell_date"] = pd.to_datetime(reb["sell_date"])
    reb = reb.sort_values("trade_date").reset_index(drop=True)

    if trade_log is None or trade_log.empty:
        gross = pd.Series(dtype=float)
    else:
        trades = trade_log.copy()
        trades["date"] = pd.to_datetime(trades["date"])
        trades["side"] = trades["side"].astype(str).str.upper()
        trades["trade_value"] = pd.to_numeric(trades["trade_value"], errors="coerce").fillna(0.0)
        by_side = trades.groupby(["date", "side"])["trade_value"].sum().unstack(fill_value=0.0)
        buy = by_side["BUY"] if "BUY" in by_side.columns else 0.0
        sell = by_side["SELL"] if "SELL" in by_side.columns else 0.0
        gross = buy + sell

    starts = reb["trade_date"].tolist()
    pre_assets = [float(initial_assets)] + pd.to_numeric(reb["end_assets"], errors="coerce").iloc[:-1].tolist()
    realized_sum = 0.0
    for i, row in reb.iterrows():
        t0 = pd.Timestamp(row["trade_date"])
        t1 = pd.Timestamp(starts[i + 1]) if i + 1 < len(starts) else pd.Timestamp(row["sell_date"]) + pd.Timedelta(days=1)
        if gross.empty:
            period_gross = 0.0
        else:
            mask = (gross.index >= t0) & (gross.index < t1)
            period_gross = float(gross.loc[mask].sum()) if bool(mask.any()) else 0.0
        assets_before = float(pre_assets[i])
        if assets_before > 0:
            realized_sum += 0.5 * period_gross / assets_before
    return realized_sum / (n_days / float(TRADING_DAYS_PER_YEAR))


def format_performance_table(
    performance: pd.DataFrame,
    horizon_days: int,
    nav_start,
    nav_end,
    n_rebalance: int,
    annual_turnover: float,
    end_assets: float,
) -> pd.DataFrame:
    """把回测绩效写成与主结果绩效相同的指标/数值两列。"""
    if "指标" in performance.columns and "数值" in performance.columns:
        lookup = dict(zip(performance["指标"].astype(str), performance["数值"]))
    else:
        lookup = performance.iloc[0].to_dict()
    rows = [
        ("持仓期", int(horizon_days)),
        ("净值起始日", str(pd.Timestamp(nav_start).date())),
        ("净值结束日", str(pd.Timestamp(nav_end).date())),
        ("调仓次数", int(n_rebalance)),
        ("年化收益", _round_metric(lookup.get("年化收益"))),
        ("基准年化收益", _round_metric(lookup.get("基准年化收益"))),
        ("年化超额收益", _round_metric(lookup.get("年化超额收益"))),
        ("累计收益", _round_metric(lookup.get("累计收益"))),
        ("累计超额收益", _round_metric(lookup.get("累计超额收益"))),
        ("最大回撤", _round_metric(lookup.get("最大回撤"))),
        ("超额最大回撤", _round_metric(lookup.get("超额最大回撤"))),
        ("夏普比", _round_metric(lookup.get("夏普比"))),
        ("跟踪误差", _round_metric(lookup.get("跟踪误差"))),
        ("年化换手", _round_metric(annual_turnover)),
        ("期末资产", int(round(float(end_assets)))),
    ]
    return pd.DataFrame(rows, columns=["指标", "数值"])


def read_performance_table(path) -> pd.DataFrame:
    """读取绩效指标。新表是指标/数值两列，旧表仍是一行宽表。"""
    frame = pd.read_csv(path)
    if "指标" in frame.columns and "数值" in frame.columns:
        lookup = {}
        for item, value in zip(frame["指标"].astype(str), frame["数值"]):
            number = pd.to_numeric(value, errors="coerce")
            lookup[item] = value if pd.isna(number) else (int(number) if item in {"持仓期", "调仓次数", "期末资产"} else float(number))
        return pd.DataFrame([lookup], index=["组合"])
    if frame.columns[0].startswith("Unnamed") or frame.columns[0] == "":
        frame = frame.set_index(frame.columns[0])
    return frame


def save_relative_nav_figure(curve: pd.DataFrame, path: Path) -> None:
    _setup_chinese_font()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    axes[0].plot(curve.index, curve["portfolio_nav"], color="#1f4e79", linewidth=1.8, label="组合净值")
    axes[0].plot(curve.index, curve["benchmark_nav"], color="#7f8c8d", linewidth=1.6, linestyle="--", label="基准净值")
    axes[0].set_ylabel("净值（初始=1）")
    axes[0].set_title("组合与基准净值")
    axes[0].legend(loc="upper left")
    axes[1].plot(curve.index, curve["relative_nav"], color="#c0392b", linewidth=1.8, label="相对净值 = 组合 / 基准")
    axes[1].axhline(1.0, color="#666666", linewidth=1.0)
    axes[1].set_ylabel("相对净值")
    axes[1].set_xlabel("日期")
    axes[1].set_title("相对基准的净值曲线")
    axes[1].legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_return_evolution_figure(
    curve: pd.DataFrame,
    path: Path,
    start_date=None,
) -> None:
    """输出组合累计收益、基准累计收益和几何超额随时间的演化图。"""
    _setup_chinese_font()
    plot = curve.copy()
    plot["portfolio_cum_return"] = plot["portfolio_nav"] - 1.0
    plot["benchmark_cum_return"] = plot["benchmark_nav"] - 1.0
    plot["geometric_excess"] = plot["relative_nav"] - 1.0
    if start_date is not None:
        start = pd.Timestamp(start_date)
        if start not in plot.index:
            origin = pd.DataFrame(
                {
                    "portfolio_cum_return": [0.0],
                    "benchmark_cum_return": [0.0],
                    "geometric_excess": [0.0],
                },
                index=pd.DatetimeIndex([start]),
            )
            plot = pd.concat([origin, plot]).sort_index()

    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.plot(plot.index, plot["portfolio_cum_return"], color="#1f4e79", linewidth=1.8, label="组合累计收益")
    ax.plot(plot.index, plot["benchmark_cum_return"], color="#7f8c8d", linewidth=1.6, linestyle="--", label="基准累计收益")
    ax.plot(plot.index, plot["geometric_excess"], color="#c0392b", linewidth=1.8, label="几何超额 = 组合净值 / 基准净值 - 1")
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.set_ylabel("累计收益")
    ax.set_xlabel("日期")
    ax.set_title("组合、基准与几何超额收益演化")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _benchmark_returns(data: MarketData, dates) -> pd.Series:
    """含分红的成分股基准收益。净值首日对齐到当日收盘，收益记 0。"""
    from pipeline.align import constituent_benchmark_returns

    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if data.benchmark_return is not None:
        ret = pd.to_numeric(pd.Series(data.benchmark_return), errors="coerce")
        ret.index = pd.DatetimeIndex(pd.to_datetime(ret.index)).normalize()
        ret = ret[~ret.index.duplicated(keep="last")].sort_index()
    elif data.benchmark_weight is not None:
        ret = constituent_benchmark_returns(data.benchmark_weight, data.returns, data.suspended)
    else:
        raise RuntimeError("组合回测需要含分红基准收益，请提供 benchmark_returns.csv 或成分股权重")
    ret = ret.reindex(dates)
    if len(ret) > 1 and ret.iloc[1:].isna().any():
        raise RuntimeError("含分红基准收益在回测净值日期上有缺失")
    ret.iloc[0] = 0.0
    return ret.astype(float)


def _benchmark_weights(data: MarketData, date, codes: pd.Index) -> pd.Series:
    if data.benchmark_weight is not None and date in data.benchmark_weight.index:
        w = pd.to_numeric(data.benchmark_weight.loc[date].reindex(codes), errors="coerce").fillna(0.0)
        if w.sum() > 0:
            return w / w.sum()
    industry = industry_on(data.industry, date).reindex(codes)
    ind_w = industry_weights_on(data.industry_weights, date)
    raw = pd.Series(0.0, index=codes, dtype=float)
    for name, members in industry.dropna().groupby(industry.dropna()).groups.items():
        members = list(members)
        weight = float(ind_w.get(str(name), 0.0))
        if weight <= 0 or not members:
            continue
        raw.loc[members] = weight / len(members)
    if raw.sum() <= 0:
        raw[:] = 1.0 / len(raw)
    return raw / raw.sum()


def _industry_benchmark(industry_exposure: np.ndarray, benchmark: np.ndarray) -> np.ndarray:
    expo = industry_exposure.T @ benchmark
    total = float(expo.sum())
    if total <= 0:
        expo = np.ones(industry_exposure.shape[1]) / industry_exposure.shape[1]
    else:
        expo = expo / total
    return expo


def _nonzero_weights_long(panel: pd.DataFrame, chunk_days: int = 60) -> pd.DataFrame:
    """按日期分段展开非零权重，避免一次 stack 出全市场长表。"""
    parts = []
    columns = panel.columns.astype(str).to_numpy()
    for start in range(0, len(panel), chunk_days):
        chunk = panel.iloc[start : start + chunk_days]
        values = chunk.to_numpy(dtype=float)
        rows, cols = np.nonzero(np.isfinite(values) & (np.abs(values) > 0))
        if len(rows) == 0:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "date": chunk.index.to_numpy()[rows],
                    "code": columns[cols],
                    "weight": values[rows, cols],
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=["date", "code", "weight"])
    return pd.concat(parts, ignore_index=True)


def _benchmark_weights_long(dates, data: MarketData, codes: pd.Index) -> pd.DataFrame:
    parts = []
    for dt in dates:
        weights = _benchmark_weights(data, dt, codes).reindex(codes).fillna(0.0)
        nz = weights[weights.abs() > 0]
        parts.append(
            pd.DataFrame(
                {
                    "date": pd.Timestamp(dt),
                    "code": nz.index.astype(str),
                    "weight": nz.to_numpy(dtype="float32"),
                }
            )
        )
        parts.append(pd.DataFrame({"date": [pd.Timestamp(dt)], "code": [CASH_KEY], "weight": [0.0]}))
    if not parts:
        return pd.DataFrame(columns=["date", "code", "weight"])
    return pd.concat(parts, ignore_index=True)


def read_portfolio_table(path_stem: Path) -> pd.DataFrame:
    """读取组合输出。优先 parquet，旧结果里的 csv 仍可读取。"""
    parquet_path = path_stem.with_suffix(".parquet")
    csv_path = path_stem.with_suffix(".csv")
    if parquet_path.exists():
        frame = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        frame = pd.read_csv(csv_path, dtype={"code": "string", "weight": "float32"})
    else:
        raise FileNotFoundError(f"找不到 {parquet_path.name} 或 {csv_path.name}")
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    if "code" in frame.columns:
        frame["code"] = frame["code"].astype(str)
    return frame


def _optimizer_keep_mask(
    signal_blocked: np.ndarray,
    previous_weight: np.ndarray,
    benchmark_weight: np.ndarray,
) -> np.ndarray:
    """缩小优化股票池，但不判断调仓日能否成交。

    信号日没有有效得分、当前没有持仓、基准权重为 0 的股票，
    既不会被买进，也不需要卖出，可以不进入这一次优化。
    当前持仓和基准成分必须保留。停牌、涨跌停仍由回测在成交日处理。
    """
    blocked = np.asarray(signal_blocked, dtype=bool)
    previous = np.asarray(previous_weight, dtype=float)
    benchmark = np.asarray(benchmark_weight, dtype=float)
    return (~blocked) | (previous > 0.0) | (benchmark > 0.0)


def _close_holdings_on_or_before(
    signal,
    eod_weights: dict,
    eod_assets: dict,
    fallback_weights: dict,
    fallback_assets: float,
) -> tuple[dict, float]:
    """信号日收盘后只能使用当日及以前的收盘持仓和资产。"""
    signal_ts = pd.Timestamp(signal).normalize()
    if not eod_assets:
        return dict(fallback_weights), float(fallback_assets)
    eligible = [dt for dt in eod_assets if pd.Timestamp(dt).normalize() <= signal_ts]
    if not eligible:
        return dict(fallback_weights), float(fallback_assets)
    asof = max(pd.Timestamp(dt).normalize() for dt in eligible)
    row = eod_weights[asof]
    weights = {str(k): float(v) for k, v in row.items() if pd.notna(v)}
    assets = float(eod_assets[asof])
    if not np.isfinite(assets) or assets <= 0:
        raise RuntimeError(f"{asof.date()} 收盘资产非正，无法作为信号日持仓")
    return weights, assets


def _remember_eod_close(result, eod_weights: dict, eod_assets: dict) -> None:
    weights = result.eod_weights.copy()
    weights.index = pd.DatetimeIndex(pd.to_datetime(weights.index)).normalize()
    assets = result.eod_assets.copy()
    assets.index = pd.DatetimeIndex(pd.to_datetime(assets.index)).normalize()
    for dt, row in weights.iterrows():
        eod_weights[pd.Timestamp(dt).normalize()] = row
    for dt, value in assets.items():
        eod_assets[pd.Timestamp(dt).normalize()] = float(value)


def _pearson_ic_on(alpha: pd.DataFrame, forward: pd.DataFrame, date, min_obs: int) -> float:
    if date not in alpha.index or date not in forward.index:
        return np.nan
    pair = pd.concat([alpha.loc[date], forward.loc[date]], axis=1, keys=["x", "y"]).dropna()
    if len(pair) < int(min_obs):
        return np.nan
    value = float(pair["x"].corr(pair["y"], method="pearson"))
    return value if np.isfinite(value) else np.nan


def _signal_grid_backward(calendar: pd.DatetimeIndex, first_signal, every: int) -> pd.DatetimeIndex:
    """从首个回测信号日按固定间隔向前延伸，得到同一套信号网格。"""
    dates = [pd.Timestamp(first_signal).normalize()]
    current = dates[0]
    step = max(int(every), 1)
    while True:
        previous = shift_trading_day(calendar, current, -step)
        if previous is None:
            break
        dates.append(pd.Timestamp(previous).normalize())
        current = dates[-1]
    return pd.DatetimeIndex(sorted(set(dates)))


def completed_signal_ics(
    data: MarketData,
    alpha: pd.DataFrame,
    config: PipelineConfig,
    horizon_days: int,
    first_signal,
) -> list[tuple[pd.Timestamp, pd.Timestamp, float]]:
    """计算同一信号网格上、持有期已经可以结算的 Pearson IC。

    持有期收益跟 rebalance_mode 走：尾盘用收盘价，VWAP 用 VWAP。
    """
    every = int(config.signal_every or horizon_days)
    grid = _signal_grid_backward(data.calendar, first_signal, every)
    forward = ic_forward_return_panel(data, config, horizon_days)
    rows: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    for signal in grid:
        sell = shift_trading_day(data.calendar, signal, config.delay + horizon_days)
        if sell is None:
            continue
        value = _pearson_ic_on(alpha, forward, signal, config.min_obs)
        if np.isfinite(value):
            rows.append((pd.Timestamp(signal).normalize(), pd.Timestamp(sell).normalize(), float(value)))
    return rows


def rolling_signal_ic(
    completed_ics: list[tuple[pd.Timestamp, pd.Timestamp, float]],
    asof,
    calendar: pd.DatetimeIndex,
    lookback_days: int,
    start,
    fallback_ic: float,
    higher_better: bool,
) -> tuple[float, str, int]:
    """用回看窗口内已经结束的持有期 IC 做平均。

    窗口为 [max(T-lookback_days, start), T]，按交易日回看。历史不足
    lookback_days 时，从 start 取到当前信号日。只统计信号日落在窗口内、
    且卖出日不晚于当前信号日的信号期。窗口内还没有任何已完成信号期时，
    返回校准窗口 IC。
    """
    asof = pd.Timestamp(asof).normalize()
    start = pd.Timestamp(start).normalize()
    window_start = shift_trading_day(calendar, asof, -int(lookback_days))
    if window_start is None or window_start < start:
        window_start = start
    finished = [
        value
        for signal, sell, value in completed_ics
        if window_start <= signal <= asof and sell <= asof
    ]
    if not finished:
        ic = float(fallback_ic)
        source = "calibration"
    else:
        ic = float(np.mean(finished))
        source = "rolling"
        if not higher_better:
            ic = -ic
    if not np.isfinite(ic):
        ic = 0.0
    return ic, source, len(finished)


def _score_on(alpha: pd.DataFrame, date, codes: pd.Index, higher_better: bool) -> np.ndarray:
    """使用已经标准化的因子得分。缺失填 0，方向按 higher_better 对齐。"""
    score = pd.to_numeric(alpha.loc[date].reindex(codes), errors="coerce").fillna(0.0)
    if not higher_better:
        score = -score
    return score.to_numpy(dtype=float)


def run_constrained_backtest(
    data: MarketData,
    alpha: pd.DataFrame,
    config: PipelineConfig,
    horizon_days: int,
    information_coefficient: float,
    backtest_start,
    backtest_end,
    output_dir: Path,
) -> dict:
    use_vwap = str(config.rebalance_mode) == "vwap"
    bt = backtest_vwap_mod() if use_vwap else backtest_mod()
    opt = optimizer_mod()
    codes = data.codes
    signals = signal_dates_every(
        data.calendar,
        backtest_start,
        backtest_end,
        every=config.signal_every or horizon_days,
        delay=config.delay,
        horizon=horizon_days,
    )
    if len(signals) < 1:
        raise RuntimeError("回测窗口内没有可交易信号")

    vol = data.volatility
    if vol is None:
        from pipeline.align import realized_vol

        vol = realized_vol(data.returns, config.vol_lookback)
    # 回测冲击成本用包含调仓日的波动率。优化器预估冲击成本只用信号日收盘的波动率。
    turnover = data.turnover
    if turnover is None:
        turnover = pd.DataFrame(1e12, index=data.calendar, columns=codes)
    if use_vwap:
        if data.vwap is None:
            raise RuntimeError("VWAP 调仓需要 vwap")
        if data.volume is None:
            raise RuntimeError("VWAP 调仓需要 volume")
        if data.limit_status_allday is None:
            raise RuntimeError("VWAP 调仓需要 limit_status_allday")
        limit_status = data.limit_status_allday
        vwap = data.vwap
        volume = data.volume
    else:
        limit_status = data.limit_status
        if limit_status is None:
            limit_status = pd.DataFrame(0, index=data.calendar, columns=codes)
        vwap = None
        volume = data.volume
    suspended = data.suspended
    if suspended is None:
        suspended = pd.DataFrame(False, index=data.calendar, columns=codes)
    preclose = data.preclose
    if preclose is None:
        preclose = data.close.shift(1)
        preclose.iloc[0] = data.close.iloc[0]
    # 优化器预估冲击成本用截至信号日收盘的近 20 日平均成交额。回测仍用当日成交额。
    amount = turnover.rolling(config.amount_lookback, min_periods=5).mean()

    init_weights = {CASH_KEY: 1.0}
    assets = float(config.initial_assets)
    known_eod_weights: dict = {}
    known_eod_assets: dict = {}
    eod_asset_parts = []
    eod_weight_parts = []
    trade_logs = []
    rebalance_rows = []
    portfolio_dir = output_dir / "portfolio"
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = portfolio_dir / "eod_ckpt"
    if ckpt_dir.exists():
        for old in ckpt_dir.glob("*"):
            old.unlink()
    for stale in (
        portfolio_dir / "trade_log.csv",
        portfolio_dir / "trade_log.parquet",
        portfolio_dir / "portfolio_weight.csv",
        portfolio_dir / "portfolio_weight.parquet",
        portfolio_dir / "benchmark_weight.csv",
        portfolio_dir / "benchmark_weight.parquet",
    ):
        if stale.exists():
            stale.unlink()

    first_trade = shift_trading_day(data.calendar, signals[0], config.delay)
    if first_trade is None:
        raise RuntimeError("第一个信号无法映射到成交日")

    fallback_ic = float(information_coefficient)
    if not np.isfinite(fallback_ic):
        fallback_ic = 0.0
    completed_ics = completed_signal_ics(data, alpha, config, horizon_days, signals[-1])

    prepare_daily_risk_returns(data, config)
    data.fundamental_descriptors = None
    data.listing_days = None
    data.is_st = None
    gc.collect()

    for i, signal in enumerate(signals):
        trade_date = shift_trading_day(data.calendar, signal, config.delay)
        if trade_date is None:
            continue
        sell_date = shift_trading_day(data.calendar, trade_date, horizon_days)
        if sell_date is None or sell_date > pd.Timestamp(backtest_end).normalize():
            continue

        gc.collect()
        ic, ic_source, n_completed_ic = rolling_signal_ic(
            completed_ics,
            signal,
            data.calendar,
            config.ic_lookback_days,
            data.calendar[0],
            fallback_ic,
            config.higher_better,
        )
        # 优化器在信号日收盘后决策。风险、暴露、行业、基准权重、已有持仓和总资产都用信号日收盘已知数据。
        risk = estimate_risk(data, signal, config)
        raw_signal = pd.to_numeric(alpha.loc[signal].reindex(codes), errors="coerce")
        score = _score_on(alpha, signal, codes, config.higher_better)
        bench = _benchmark_weights(data, signal, codes).reindex(codes).fillna(0.0).to_numpy(dtype=float)
        bench = bench / bench.sum()
        industry = np.asarray(risk["industry_exposure"], dtype=float).copy()
        if industry.shape[0] != len(codes):
            raise ValueError("行业暴露行数与股票数不一致")
        # 优化器要求每只股票的行业暴露之和为 1。当日行业缺失的股票归入未分类，但不因此获得中性得分。
        missing_industry = np.abs(industry.sum(axis=1) - 1.0) > 1e-6
        if missing_industry.any():
            industry = np.column_stack([industry, missing_industry.astype(float)])
        bench_ind = _industry_benchmark(industry, bench)

        signal_weights, signal_assets = _close_holdings_on_or_before(
            signal,
            known_eod_weights,
            known_eod_assets,
            init_weights,
            assets,
        )
        prev_stock = np.array([float(signal_weights.get(c, 0.0)) for c in codes], dtype=float)
        avg_amt = pd.to_numeric(amount.loc[signal].reindex(codes), errors="coerce").fillna(0.0).to_numpy()
        avg_vol = pd.to_numeric(vol.loc[signal].reindex(codes), errors="coerce").fillna(0.0).to_numpy()

        # 缺失风险的股票：特异方差给截面中位数，暴露保持，得分置 0
        spec = np.asarray(risk["specific_variance"], dtype=float).copy()
        expo = np.asarray(risk["factor_exposure"], dtype=float).copy()
        cov = np.asarray(risk["factor_covariance"], dtype=float)
        bad = ~np.isfinite(spec) | (spec < 0) | ~np.isfinite(expo).all(axis=1)
        if bad.any():
            med = np.nanmedian(spec[~bad]) if (~bad).any() else 1e-4
            spec[bad] = med
            expo[bad] = 0.0
            expo[bad, 0] = 1.0
            score[bad] = 0.0
        # 信号日不在股票池、因子缺失的股票不给中性得分，避免进入组合
        raw_values = raw_signal.to_numpy(dtype=float)
        signal_blocked = ~np.isfinite(raw_values) | missing_industry
        score[~np.isfinite(raw_values)] = -10.0
        score[missing_industry] = -10.0
        # 只按信号日得分、当前持仓和基准权重缩小股票池，不预判调仓日能否成交。
        keep = _optimizer_keep_mask(signal_blocked, prev_stock, bench)
        if not np.any(keep):
            raise RuntimeError("优化股票池为空")
        bench_keep = bench[keep]
        bench_keep_sum = float(bench_keep.sum())
        if bench_keep_sum <= 0:
            raise RuntimeError("优化股票池里没有基准权重")
        bench_keep = bench_keep / bench_keep_sum

        try:
            solved = opt.optimize_portfolio(
                factor_alpha=score[keep],
                information_coefficient=ic,
                factor_exposure=expo[keep],
                factor_covariance=cov,
                specific_variance=spec[keep],
                industry_exposure=industry[keep],
                benchmark_weight=bench_keep,
                benchmark_industry_weight=bench_ind,
                previous_weight=prev_stock[keep],
                average_volume=avg_amt[keep],
                average_volatility=avg_vol[keep],
                tracking_error_limit=config.tracking_error_limit,
                horizon_days=horizon_days,
                total_asset=signal_assets,
                slippage=config.slippage,
                stock_deviation=config.stock_deviation,
                industry_deviation=config.industry_deviation,
                constituent_share_min=config.constituent_share_min,
            )
        except Exception as exc:
            raise RuntimeError(
                f"信号日 {pd.Timestamp(signal).date()} 优化失败: {exc}"
            ) from exc

        weight_full = np.zeros(len(codes), dtype=float)
        weight_full[keep] = np.asarray(solved["weight"], dtype=float)
        solved["weight"] = weight_full
        solved["active_weight"] = weight_full - bench

        held = {
            str(code)
            for code, weight in init_weights.items()
            if str(code) != CASH_KEY and float(weight) != 0.0
        }
        target = {CASH_KEY: 0.0}
        for code, w in zip(codes, solved["weight"]):
            weight = float(max(w, 0.0))
            name = str(code)
            if weight != 0.0 or name in held:
                target[name] = weight
        total_w = sum(target.values())
        target = {k: v / total_w for k, v in target.items()}
        init_for_backtest = {CASH_KEY: float(init_weights.get(CASH_KEY, 0.0))}
        for name in held.union(target):
            if name == CASH_KEY:
                continue
            init_for_backtest[name] = float(init_weights.get(name, 0.0))

        signal_nav = float(signal_assets)
        later_same_trade = False
        for later_signal in signals[i + 1 :]:
            later_trade = shift_trading_day(data.calendar, later_signal, config.delay)
            if later_trade is None:
                continue
            later_sell = shift_trading_day(data.calendar, later_trade, horizon_days)
            if later_sell is None or later_sell > pd.Timestamp(backtest_end).normalize():
                continue
            if later_trade == sell_date:
                later_same_trade = True
                break
        if use_vwap:
            result = bt.run_backtest(
                close=data.close,
                returns=data.returns,
                turnover=turnover,
                volatility=vol,
                limit_status=limit_status,
                suspended=suspended,
                preclose=preclose,
                vwap=vwap,
                volume=volume,
                participation_rate=config.vwap_participation,
                include_end_date=not later_same_trade,
                rebalance_date=trade_date,
                signal_date=signal,
                signal_nav=signal_nav,
                horizon_days=horizon_days,
                initial_weights=init_for_backtest,
                initial_assets=assets,
                target_weights=target,
                slippage=config.slippage,
                impact_coef=config.impact_coef,
            )
        else:
            result = bt.run_backtest(
                close=data.close,
                returns=data.returns,
                turnover=turnover,
                volatility=vol,
                limit_status=limit_status,
                suspended=suspended,
                preclose=preclose,
                include_end_date=not later_same_trade,
                rebalance_date=trade_date,
                signal_date=signal,
                signal_nav=signal_nav,
                horizon_days=horizon_days,
                initial_weights=init_for_backtest,
                initial_assets=assets,
                target_weights=target,
                slippage=config.slippage,
                impact_coef=config.impact_coef,
            )
        _remember_eod_close(result, known_eod_weights, known_eod_assets)
        eod_weight_parts.append(result.eod_weights)
        if not result.trade_log.empty:
            trade_logs.append(result.trade_log)

        eod_asset_parts.append(result.eod_assets)
        if (i + 1) % 20 == 0 or i == 0:
            print(
                f"组合回测进度 {i + 1}/{len(signals)}，优化股票 {int(keep.sum())}/{len(codes)}",
                flush=True,
            )
            checkpoint = output_dir / "portfolio"
            checkpoint.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rebalance_rows).to_csv(checkpoint / "rebalance_log.csv", index=False, encoding="utf-8-sig")

        init_weights = {str(k): float(v) for k, v in result.end_weights.items()}
        assets = float(result.end_assets)
        if (i + 1) % 20 == 0:
            gc.collect()
        rebalance_rows.append(
            {
                "signal_date": signal,
                "trade_date": trade_date,
                "sell_date": sell_date,
                "status": "ok",
                "information_coefficient": ic,
                "ic_source": ic_source,
                "n_completed_ic": n_completed_ic,
                "period_return": float(result.period_return),
                "end_assets": assets,
                "turnover_one_way": float(solved["turnover_one_way"]),
                "transaction_cost": float(solved["transaction_cost"]),
                "tracking_error_annual": float(solved["tracking_error_annual"]),
                "constituent_share": float(solved["constituent_share"]),
                "rebalance_complete": bool(result.rebalance_complete),
            }
        )

    if not eod_asset_parts:
        fail_dir = output_dir / "portfolio"
        fail_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rebalance_rows).to_csv(fail_dir / "rebalance_log.csv", index=False, encoding="utf-8-sig")
        raise RuntimeError("组合回测没有产生任何持仓")

    assets_s = pd.concat(eod_asset_parts).sort_index()
    assets_s = assets_s[~assets_s.index.duplicated(keep="last")]
    eod_asset_parts.clear()
    gc.collect()
    eod_w = pd.concat(eod_weight_parts).sort_index()
    eod_w = eod_w[~eod_w.index.duplicated(keep="last")].fillna(0.0)
    eod_weight_parts.clear()
    weights_long = _nonzero_weights_long(eod_w)
    weights_long["weight"] = weights_long["weight"].astype("float32")

    # 初始资产对应净值 1。首日收益 = 首日收盘资产 / 初始资产 - 1，包含第一次建仓成本。
    initial_assets = float(config.initial_assets)
    port_ret = assets_s.pct_change()
    port_ret.iloc[0] = float(assets_s.iloc[0]) / initial_assets - 1.0
    port_nav = pd.DataFrame({"date": assets_s.index, "total_asset": assets_s.values, "return": port_ret.values})

    # 基准用前一日成分权重乘以当日含分红个股收益。尾盘和 VWAP 共用同一条基准净值。
    bench_ret = _benchmark_returns(data, assets_s.index)
    bench_rows = [{"date": dt, "return": float(bench_ret.loc[dt])} for dt in assets_s.index]

    out = output_dir / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    bench_weight_long = _benchmark_weights_long(assets_s.index, data, codes)
    gc.collect()

    bench_nav = pd.DataFrame(bench_rows)
    curve, performance = build_nav_and_performance(port_nav, bench_nav, rf=config.rf)
    bench_nav = bench_nav.copy()
    bench_nav["nav"] = curve["benchmark_nav"].to_numpy()
    port_nav = port_nav.copy()
    port_nav["nav"] = curve["portfolio_nav"].to_numpy()
    port_nav["relative_nav"] = curve["relative_nav"].to_numpy()

    rebalance_log = pd.DataFrame(rebalance_rows)
    if trade_logs:
        trade_log = pd.concat(trade_logs, ignore_index=True)
    else:
        trade_log = pd.DataFrame()
    n_rebalance = int((rebalance_log["status"] == "ok").sum()) if not rebalance_log.empty else 0
    annual_turnover = annualized_realized_turnover(
        trade_log,
        rebalance_log,
        assets_s.index,
        config.initial_assets,
    )
    performance = performance.copy()
    performance["年化换手"] = annual_turnover
    performance_table = format_performance_table(
        performance,
        horizon_days=horizon_days,
        nav_start=assets_s.index[0],
        nav_end=assets_s.index[-1],
        n_rebalance=n_rebalance,
        annual_turnover=annual_turnover,
        end_assets=assets,
    )

    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    rebalance_log.to_csv(out / "rebalance_log.csv", index=False, encoding="utf-8-sig")
    port_nav.to_csv(out / "portfolio_nav.csv", index=False, encoding="utf-8-sig")
    bench_nav.to_csv(out / "benchmark_nav.csv", index=False, encoding="utf-8-sig")
    curve.to_csv(out / "相对基准净值曲线.csv", encoding="utf-8-sig")
    performance_table.to_csv(out / "绩效指标.csv", index=False, encoding="utf-8-sig")
    save_relative_nav_figure(curve, fig_dir / "相对基准净值曲线.png")
    start_date = shift_trading_day(data.calendar, assets_s.index[0], -1)
    save_return_evolution_figure(curve, fig_dir / "收益演化.png", start_date=start_date)
    weights_long.to_parquet(out / "portfolio_weight.parquet", index=False)
    bench_weight_long.to_parquet(out / "benchmark_weight.parquet", index=False)
    trade_log.to_parquet(out / "trade_log.parquet", index=False)
    trade_logs.clear()

    return {
        "rebalance_log": rebalance_log,
        "portfolio_nav": port_nav,
        "benchmark_nav": bench_nav,
        "nav_curve": curve,
        "performance": performance,
        "portfolio_weight": weights_long,
        "benchmark_weight": pd.DataFrame(bench_weight_long),
        "eod_weights": eod_w,
        "end_assets": assets,
        "n_rebalance": n_rebalance,
    }
