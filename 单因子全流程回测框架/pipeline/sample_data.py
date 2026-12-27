# -*- coding: utf-8 -*-
"""生成一套已对齐的示例输入。原始 alpha 已初步计算，尚未标准化。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path

from pipeline.schema import MarketData


def make_sample_market_data(
    n_days: int = 1600,
    n_stocks: int = 60,
    seed: int = 7,
) -> MarketData:
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2023-01-03", periods=n_days)
    codes = pd.Index([f"{i:06d}" for i in range(1, n_stocks + 1)])
    industries = ["银行", "医药", "电子", "食品", "机械", "公用"]
    industry = pd.Series({c: industries[i % len(industries)] for i, c in enumerate(codes)})
    industry_weights = pd.Series({name: 1.0 / len(industries) for name in industries})

    cap0 = rng.uniform(5e9, 8e10, size=n_stocks)
    close = pd.DataFrame(index=calendar, columns=codes, dtype=float)
    close.iloc[0] = rng.uniform(8.0, 30.0, size=n_stocks)
    raw_alpha = pd.DataFrame(index=calendar, columns=codes, dtype=float)
    raw_alpha.iloc[0] = rng.normal(size=n_stocks)
    value = pd.DataFrame(index=calendar, columns=codes, dtype=float)
    size_f = pd.DataFrame(index=calendar, columns=codes, dtype=float)
    mom = pd.DataFrame(index=calendar, columns=codes, dtype=float)
    value.iloc[0] = rng.normal(size=n_stocks)
    size_f.iloc[0] = np.log(cap0)
    mom.iloc[0] = rng.normal(size=n_stocks)

    returns = pd.DataFrame(0.0, index=calendar, columns=codes)
    for t in range(1, n_days):
        raw_alpha.iloc[t] = 0.90 * raw_alpha.iloc[t - 1] + rng.normal(scale=0.45, size=n_stocks)
        value.iloc[t] = 0.95 * value.iloc[t - 1] + rng.normal(scale=0.25, size=n_stocks)
        mom.iloc[t] = 0.80 * mom.iloc[t - 1] + rng.normal(scale=0.40, size=n_stocks)
        shock = rng.normal(0.0002, 0.018, size=n_stocks)
        # 原始 alpha 对随后数日收益有衰减的预测力
        shock += 0.006 * raw_alpha.iloc[t - 1].to_numpy()
        if t >= 2:
            shock += 0.003 * raw_alpha.iloc[t - 2].to_numpy()
        returns.iloc[t] = shock
        close.iloc[t] = close.iloc[t - 1] * (1.0 + shock)
        size_f.iloc[t] = np.log(cap0 * (close.iloc[t] / close.iloc[0]))

    market_cap = pd.DataFrame(
        np.outer(np.ones(n_days), cap0) * (close.to_numpy() / close.iloc[0].to_numpy()),
        index=calendar,
        columns=codes,
    )
    turnover = pd.DataFrame(rng.uniform(6e7, 2.5e8, size=(n_days, n_stocks)), index=calendar, columns=codes)
    volume = turnover / close.replace(0.0, np.nan)
    shares = pd.DataFrame(np.outer(np.ones(n_days), cap0 / close.iloc[0].to_numpy()), index=calendar, columns=codes)
    listing_days = pd.DataFrame(
        np.arange(1, n_days + 1, dtype=float)[:, None].repeat(n_stocks, axis=1),
        index=calendar,
        columns=codes,
    )
    pb = pd.DataFrame(rng.uniform(0.8, 4.5, size=(n_days, n_stocks)), index=calendar, columns=codes)
    pe = pd.DataFrame(rng.uniform(8.0, 35.0, size=(n_days, n_stocks)), index=calendar, columns=codes)
    volatility = returns.rolling(20, min_periods=5).std()
    limit_status = pd.DataFrame(0, index=calendar, columns=codes)
    suspended = pd.DataFrame(False, index=calendar, columns=codes)
    preclose = close.shift(1)
    preclose.iloc[0] = close.iloc[0]
    vwap = (turnover / volume.replace(0.0, np.nan)).where(volume > 0)
    limit_status_allday = limit_status.copy()
    # 少量缺失，检验对齐和剔除
    miss = rng.random(raw_alpha.shape) < 0.03
    raw_alpha = raw_alpha.mask(miss)

    cap_weight = market_cap.div(market_cap.sum(axis=1), axis=0)
    benchmark_return = (returns.fillna(0.0) * cap_weight.shift(1).fillna(cap_weight)).sum(axis=1)
    benchmark_return.iloc[0] = 0.0
    benchmark_close = (1.0 + benchmark_return).cumprod() * 1000.0

    def _field(low, high):
        return pd.DataFrame(rng.uniform(low, high, size=(n_days, n_stocks)), index=calendar, columns=codes)

    descriptors = {
        "pb": pb,
        "pe": pe,
        "btop": 1.0 / pb,
        "etop": 1.0 / pe,
        "epibs": _field(0.02, 0.12),
        "cetop": _field(0.02, 0.15),
        "sgro": _field(-0.15, 0.35),
        "egro": _field(-0.20, 0.40),
        "egibs": _field(-0.10, 0.30),
        "egibs_s": _field(-0.10, 0.30),
        "mlev": _field(1.05, 2.80),
        "dtoa": _field(0.15, 0.75),
        "blev": _field(1.10, 3.20),
    }

    return MarketData(
        calendar=calendar,
        close=close,
        returns=returns,
        alpha=raw_alpha,
        market_cap=market_cap,
        industry=industry,
        industry_weights=industry_weights,
        turnover=turnover,
        volume=volume,
        shares_outstanding=shares,
        volatility=volatility,
        limit_status=limit_status,
        suspended=suspended,
        preclose=preclose,
        vwap=vwap,
        limit_status_allday=limit_status_allday,
        listing_days=listing_days,
        benchmark_weight=cap_weight,
        benchmark_close=benchmark_close,
        benchmark_return=benchmark_return,
        existing_factors={"value": value, "size": size_f, "mom": mom},
        fundamental_descriptors=descriptors,
        codes=codes,
    )


def dump_sample_data_dir(data_dir: str | Path, **kwargs) -> Path:
    """把示例数据写成统一目录，便于命令行 --data-dir 调用。"""
    data = make_sample_market_data(**kwargs)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    factor_dir = data_dir / "existing_factors"
    factor_dir.mkdir(exist_ok=True)

    def _write_panel(panel, name):
        out = panel.copy()
        out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
        out.to_csv(data_dir / name, encoding="utf-8-sig")

    pd.Series(pd.to_datetime(data.calendar).strftime("%Y-%m-%d"), name="date").to_csv(
        data_dir / "calendar.csv", index=False, encoding="utf-8-sig"
    )
    _write_panel(data.close, "close.csv")
    _write_panel(data.returns, "returns.csv")
    _write_panel(data.alpha, "alpha.csv")
    _write_panel(data.market_cap, "market_cap.csv")
    _write_panel(data.turnover, "turnover.csv")
    _write_panel(data.volume, "volume.csv")
    _write_panel(data.shares_outstanding, "shares_outstanding.csv")
    _write_panel(data.listing_days, "listing_days.csv")
    _write_panel(data.volatility, "volatility.csv")
    _write_panel(data.limit_status, "limit_status.csv")
    _write_panel(data.limit_status_allday, "limit_status_allday.csv")
    _write_panel(data.suspended.astype(int), "suspended.csv")
    _write_panel(data.preclose, "preclose.csv")
    _write_panel(data.vwap, "vwap.csv")
    if data.benchmark_close is not None:
        bench = pd.DataFrame(
            {
                "date": pd.to_datetime(data.calendar).strftime("%Y-%m-%d"),
                "close": pd.to_numeric(data.benchmark_close.reindex(data.calendar), errors="coerce").to_numpy(),
                "returns": pd.to_numeric(data.benchmark_return.reindex(data.calendar), errors="coerce").to_numpy()
                if data.benchmark_return is not None
                else pd.Series(data.benchmark_close).pct_change().fillna(0.0).to_numpy(),
            }
        )
        bench.to_csv(data_dir / "benchmark_index.csv", index=False, encoding="utf-8-sig")
    if data.benchmark_return is not None:
        replica = pd.DataFrame(
            {
                "date": pd.to_datetime(data.calendar).strftime("%Y-%m-%d"),
                "return": pd.to_numeric(data.benchmark_return.reindex(data.calendar), errors="coerce").to_numpy(),
                "nav": (1.0 + pd.to_numeric(data.benchmark_return.reindex(data.calendar), errors="coerce").fillna(0.0)).cumprod().to_numpy(),
            }
        )
        replica.to_csv(data_dir / "benchmark_returns.csv", index=False, encoding="utf-8-sig")
    if data.benchmark_weight is not None:
        _write_panel(data.benchmark_weight, "benchmark_weight.csv")
    data.industry.rename("industry").rename_axis("code").to_csv(data_dir / "industry.csv", encoding="utf-8-sig")
    data.industry_weights.rename("weight").rename_axis("industry").to_csv(
        data_dir / "industry_weights.csv", encoding="utf-8-sig"
    )
    for name, panel in data.existing_factors.items():
        out = panel.copy()
        out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
        out.to_csv(factor_dir / f"{name}.csv", encoding="utf-8-sig")
    field_dir = data_dir / "fields"
    field_dir.mkdir(exist_ok=True)
    for name, panel in (data.fundamental_descriptors or {}).items():
        out = panel.copy()
        out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
        out.to_csv(field_dir / f"{name}.csv", encoding="utf-8-sig")
    return data_dir
