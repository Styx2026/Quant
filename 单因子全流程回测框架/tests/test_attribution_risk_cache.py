# -*- coding: utf-8 -*-
"""收益归因使用风险模型的因子、因子收益和特质收益。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.align import align_market_data
from pipeline.attribution_step import run_attribution_step
from pipeline.config import PipelineConfig
from pipeline.risk import prepare_daily_risk_returns
from pipeline.sample_data import make_sample_market_data


def _weights_long(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dt, row in panel.iterrows():
        for code, weight in row.items():
            if abs(float(weight)) > 0:
                rows.append({"date": dt, "code": code, "weight": float(weight)})
        rows.append({"date": dt, "code": "CASH", "weight": 0.0})
    return pd.DataFrame(rows)


def test_attribution_uses_risk_cache_factors(tmp_path):
    data = align_market_data(make_sample_market_data(n_days=80, n_stocks=24, seed=5))
    config = PipelineConfig(
        risk_model="cne5",
        attribution_model="cne5",
        min_obs=8,
        risk_cache_dir=str(tmp_path / "risk_cache"),
    )
    cache = prepare_daily_risk_returns(data, config, model="cne5")
    dates = data.calendar[20:50]
    codes = data.codes
    port = pd.DataFrame(0.0, index=dates, columns=codes)
    bench = pd.DataFrame(0.0, index=dates, columns=codes)
    port.loc[:, codes[:8]] = 1.0 / 8.0
    bench.loc[:, :] = 1.0 / len(codes)

    port_ret = []
    bench_ret = []
    assets = [1.0]
    for i, dt in enumerate(dates):
        if i == 0:
            port_ret.append(0.0)
            bench_ret.append(0.0)
            continue
        lag = dates[i - 1]
        r = data.returns.loc[dt].reindex(codes).fillna(0.0)
        pr = float((port.loc[lag] * r).sum())
        br = float((bench.loc[lag] * r).sum())
        port_ret.append(pr)
        bench_ret.append(br)
        assets.append(assets[-1] * (1.0 + pr))

    portfolio = {
        "portfolio_weight": _weights_long(port),
        "benchmark_weight": _weights_long(bench),
        "portfolio_nav": pd.DataFrame({"date": dates, "total_asset": assets, "return": port_ret}),
        "benchmark_nav": pd.DataFrame({"date": dates, "return": bench_ret}),
    }
    result = run_attribution_step(data, portfolio, tmp_path / "out", config)
    assert not (tmp_path / "out" / "attribution" / "_expo").exists()
    daily = result["daily_attribution"]
    factor_daily = result["daily_factor_attribution"]
    detail = result["period_factor_attribution"]

    first_day = daily.iloc[0]
    assert pd.Timestamp(first_day["date"]) == pd.Timestamp(dates[0])
    assert pd.Timestamp(first_day["lag_date"]) == pd.Timestamp(data.calendar[data.calendar < dates[0]][-1])
    assert abs(float(first_day["portfolio_cash_weight_lag"]) - 1.0) < 1e-12
    assert abs(float(first_day["excess_return"]) - float(first_day["unexplained"])) < 1e-10
    holding_days = daily.iloc[1:]
    assert bool(holding_days["used_given_factor_return"].all())
    assert "country" in set(factor_daily["factor"])
    assert "market" not in set(factor_daily["factor"])
    assert any(str(name).startswith("ind_") for name in factor_daily["factor"])
    assert "size" in set(factor_daily["factor"])
    assert set(cache.factor_returns.columns).issubset(set(detail["item"]))

    sample_day = pd.Timestamp(daily["date"].iloc[5])
    sample = factor_daily.loc[factor_daily["date"] == sample_day]
    rebuilt = sample["active_exposure_lag"] * sample["factor_return"]
    assert np.allclose(sample["contrib"].to_numpy(dtype=float), rebuilt.to_numpy(dtype=float), equal_nan=True)

    cache_row = cache.factor_returns.loc[sample_day]
    merged = sample.set_index("factor")["factor_return"]
    common = [name for name in merged.index if name in cache_row.index and np.isfinite(cache_row[name])]
    assert common
    assert np.allclose(merged.loc[common].to_numpy(dtype=float), cache_row.loc[common].to_numpy(dtype=float))

    linked = float(detail["contrib_linked"].sum())
    target = float(result["period_attribution"].set_index("item").loc["excess_linked_return", "value"])
    assert abs(linked - target) < 1e-8
