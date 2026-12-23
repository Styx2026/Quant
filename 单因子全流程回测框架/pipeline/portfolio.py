# -*- coding: utf-8 -*-
"""带约束和成本的多期组合回测。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from pipeline.align import industry_on, industry_weights_on, shift_trading_day, signal_dates_every
from pipeline.config import PipelineConfig
from pipeline.imports import backtest_mod, optimizer_mod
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


def _score_on(alpha: pd.DataFrame, date, codes: pd.Index, higher_better: bool) -> np.ndarray:
    score = pd.to_numeric(alpha.loc[date].reindex(codes), errors="coerce")
    mu = score.mean()
    sd = score.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        z = score.fillna(0.0) * 0.0
    else:
        z = (score - mu) / sd
    z = z.fillna(0.0)
    if not higher_better:
        z = -z
    return z.to_numpy(dtype=float)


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
    bt = backtest_mod()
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
    turnover = data.turnover
    if turnover is None:
        turnover = pd.DataFrame(1e12, index=data.calendar, columns=codes)
    limit_status = data.limit_status
    if limit_status is None:
        limit_status = pd.DataFrame(0, index=data.calendar, columns=codes)
    suspended = data.suspended
    if suspended is None:
        suspended = pd.DataFrame(False, index=data.calendar, columns=codes)
    amount = turnover.rolling(config.amount_lookback, min_periods=5).mean().shift(1)

    init_weights = {CASH_KEY: 1.0}
    assets = float(config.initial_assets)
    eod_weight_frames = []
    eod_asset_parts = []
    nav_rows = []
    bench_nav_rows = []
    trade_logs = []
    rebalance_rows = []

    # 基准净值：用前一日基准权重乘当日收益
    bench_w_hist = {}
    bench_level = 1.0
    prev_bench = None

    first_trade = shift_trading_day(data.calendar, signals[0], config.delay)
    if first_trade is None:
        raise RuntimeError("第一个信号无法映射到成交日")

    # 回测从首个成交日开始记账
    for dt in data.calendar[(data.calendar >= first_trade) & (data.calendar <= pd.Timestamp(backtest_end))]:
        bench_w_hist[dt] = _benchmark_weights(data, dt, codes)

    ic = float(information_coefficient)
    if not np.isfinite(ic):
        ic = 0.0

    prepare_daily_risk_returns(data, config)

    for i, signal in enumerate(signals):
        trade_date = shift_trading_day(data.calendar, signal, config.delay)
        if trade_date is None:
            continue
        sell_date = shift_trading_day(data.calendar, trade_date, horizon_days)
        if sell_date is None or sell_date > pd.Timestamp(backtest_end).normalize():
            continue

        risk = estimate_risk(data, trade_date, config)
        raw_signal = pd.to_numeric(alpha.loc[signal].reindex(codes), errors="coerce")
        score = _score_on(alpha, signal, codes, config.higher_better)
        bench = _benchmark_weights(data, trade_date, codes).reindex(codes).fillna(0.0).to_numpy(dtype=float)
        bench = bench / bench.sum()
        industry = np.asarray(risk["industry_exposure"], dtype=float).copy()
        if industry.shape[0] != len(codes):
            raise ValueError("行业暴露行数与股票数不一致")
        # 优化器要求每只股票的行业暴露之和为 1。当日行业缺失的股票归入未分类，但不因此获得中性得分。
        missing_industry = np.abs(industry.sum(axis=1) - 1.0) > 1e-6
        if missing_industry.any():
            industry = np.column_stack([industry, missing_industry.astype(float)])
        bench_ind = _industry_benchmark(industry, bench)

        prev_stock = np.array([float(init_weights.get(c, 0.0)) for c in codes], dtype=float)
        avg_amt = pd.to_numeric(amount.loc[trade_date].reindex(codes), errors="coerce").fillna(0.0).to_numpy()
        avg_vol = pd.to_numeric(vol.loc[trade_date].reindex(codes), errors="coerce").fillna(0.0).to_numpy()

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
        score[~np.isfinite(raw_signal.to_numpy(dtype=float))] = -10.0
        score[missing_industry] = -10.0

        try:
            solved = opt.optimize_portfolio(
                factor_alpha=score,
                information_coefficient=ic,
                factor_exposure=expo,
                factor_covariance=cov,
                specific_variance=spec,
                industry_exposure=industry,
                benchmark_weight=bench,
                benchmark_industry_weight=bench_ind,
                previous_weight=prev_stock,
                average_volume=avg_amt,
                average_volatility=avg_vol,
                tracking_error_limit=config.tracking_error_limit,
                horizon_days=horizon_days,
                total_asset=assets,
                slippage=config.slippage,
                stock_deviation=config.stock_deviation,
                industry_deviation=config.industry_deviation,
                constituent_share_min=config.constituent_share_min,
            )
        except Exception as exc:
            rebalance_rows.append(
                {
                    "signal_date": signal,
                    "trade_date": trade_date,
                    "status": f"optimize_failed: {exc}",
                }
            )
            continue

        target = {CASH_KEY: 0.0}
        for code, w in zip(codes, solved["weight"]):
            target[str(code)] = float(max(w, 0.0))
        total_w = sum(target.values())
        target = {k: v / total_w for k, v in target.items()}

        result = bt.run_backtest(
            close=data.close,
            returns=data.returns,
            turnover=turnover,
            volatility=vol,
            limit_status=limit_status,
            suspended=suspended,
            rebalance_date=trade_date,
            horizon_days=horizon_days,
            initial_weights=init_weights,
            initial_assets=assets,
            target_weights=target,
            slippage=config.slippage,
            impact_coef=config.impact_coef,
        )
        if not result.trade_log.empty:
            trade_logs.append(result.trade_log)

        eod_weight_frames.append(result.eod_weights)
        eod_asset_parts.append(result.eod_assets)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"组合回测进度 {i + 1}/{len(signals)}", flush=True)
            checkpoint = output_dir / "portfolio"
            checkpoint.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rebalance_rows).to_csv(checkpoint / "rebalance_log.csv", index=False, encoding="utf-8-sig")

        init_weights = {str(k): float(v) for k, v in result.end_weights.items()}
        assets = float(result.end_assets)
        rebalance_rows.append(
            {
                "signal_date": signal,
                "trade_date": trade_date,
                "sell_date": sell_date,
                "status": "ok",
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

    eod_w = pd.concat(eod_weight_frames).sort_index()
    eod_w = eod_w[~eod_w.index.duplicated(keep="last")]
    eod_weight_frames.clear()
    assets_s = pd.concat(eod_asset_parts).sort_index()
    assets_s = assets_s[~assets_s.index.duplicated(keep="last")]
    eod_asset_parts.clear()
    weights_long = _nonzero_weights_long(eod_w)

    # 初始资产对应净值 1。首日收益 = 首日收盘资产 / 初始资产 - 1，包含第一次建仓成本。
    initial_assets = float(config.initial_assets)
    port_ret = assets_s.pct_change()
    port_ret.iloc[0] = float(assets_s.iloc[0]) / initial_assets - 1.0
    port_nav = pd.DataFrame({"date": assets_s.index, "total_asset": assets_s.values, "return": port_ret.values})

    bench_rows = []
    prev_w = None
    for dt in assets_s.index:
        if prev_w is None:
            # 基准同样从净值 1 起步；首日尚未持有基准组合，收益记 0。
            bench_rows.append({"date": dt, "return": 0.0})
        else:
            r = data.returns.loc[dt].reindex(codes).fillna(0.0)
            br = float((prev_w.reindex(codes).fillna(0.0) * r).sum())
            bench_rows.append({"date": dt, "return": br})
        prev_w = bench_w_hist.get(dt, _benchmark_weights(data, dt, codes))

    bench_panel = pd.DataFrame(
        [bench_w_hist.get(dt, _benchmark_weights(data, dt, codes)).reindex(codes).fillna(0.0) for dt in assets_s.index],
        index=assets_s.index,
    )
    bench_weight_long = _nonzero_weights_long(bench_panel)
    cash_rows = pd.DataFrame({"date": assets_s.index, "code": CASH_KEY, "weight": 0.0})
    bench_weight_long = pd.concat([bench_weight_long, cash_rows], ignore_index=True)

    bench_nav = pd.DataFrame(bench_rows)
    curve, performance = build_nav_and_performance(port_nav, bench_nav, rf=config.rf)
    bench_nav = bench_nav.copy()
    bench_nav["nav"] = curve["benchmark_nav"].to_numpy()
    port_nav = port_nav.copy()
    port_nav["nav"] = curve["portfolio_nav"].to_numpy()
    port_nav["relative_nav"] = curve["relative_nav"].to_numpy()

    out = output_dir / "portfolio"
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    pd.DataFrame(rebalance_rows).to_csv(out / "rebalance_log.csv", index=False, encoding="utf-8-sig")
    port_nav.to_csv(out / "portfolio_nav.csv", index=False, encoding="utf-8-sig")
    bench_nav.to_csv(out / "benchmark_nav.csv", index=False, encoding="utf-8-sig")
    curve.to_csv(out / "相对基准净值曲线.csv", encoding="utf-8-sig")
    performance.to_csv(out / "绩效指标.csv", encoding="utf-8-sig")
    save_relative_nav_figure(curve, fig_dir / "相对基准净值曲线.png")
    start_date = shift_trading_day(data.calendar, assets_s.index[0], -1)
    save_return_evolution_figure(curve, fig_dir / "收益演化.png", start_date=start_date)
    weights_long.to_csv(out / "portfolio_weight.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bench_weight_long).to_csv(out / "benchmark_weight.csv", index=False, encoding="utf-8-sig")
    if trade_logs:
        trade_path = out / "trade_log.csv"
        wrote_header = False
        for piece in trade_logs:
            piece.to_csv(trade_path, mode="w" if not wrote_header else "a", header=not wrote_header, index=False, encoding="utf-8-sig")
            wrote_header = True
        trade_logs.clear()

    return {
        "rebalance_log": pd.DataFrame(rebalance_rows),
        "portfolio_nav": port_nav,
        "benchmark_nav": bench_nav,
        "nav_curve": curve,
        "performance": performance,
        "portfolio_weight": weights_long,
        "benchmark_weight": pd.DataFrame(bench_weight_long),
        "eod_weights": eod_w,
        "end_assets": assets,
        "n_rebalance": int((pd.DataFrame(rebalance_rows)["status"] == "ok").sum()) if rebalance_rows else 0,
    }
