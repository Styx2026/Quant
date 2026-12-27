"""VWAP 归因的分段收益测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 收益归因_vwap import run_attribution_vwap


def test_vwap_attribution_splits_morning_and_afternoon() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    codes = [f"{i:06d}" for i in range(1, 31)]
    close = pd.DataFrame(10.0, index=dates, columns=codes)
    preclose = pd.DataFrame(10.0, index=dates, columns=codes)
    vwap = pd.DataFrame(10.0, index=dates, columns=codes)
    close.loc[dates[1]] = 11.0
    vwap.loc[dates[1]] = 10.5
    preclose.loc[dates[1]] = 10.0

    weights = []
    for dt in dates:
        for code in codes[:5]:
            weights.append({"date": dt, "code": code, "weight": 0.2})
        weights.append({"date": dt, "code": "CASH", "weight": 0.0})
    weight = pd.DataFrame(weights)

    # 组合上午 5%，下午约 4.76%，日收益按两段连乘。
    day_ret = (10.5 / 10.0) * (11.0 / 10.5) - 1.0
    nav = pd.DataFrame(
        {
            "date": dates[1:],
            "return": [day_ret, 0.0],
            "total_asset": [1.0 + day_ret, 1.0 + day_ret],
        }
    )
    bench_nav = pd.DataFrame({"date": dates[1:], "return": [day_ret, 0.0]})

    exposure_rows = []
    for dt in dates:
        for i, code in enumerate(codes):
            exposure_rows.append(
                {
                    "date": dt,
                    "code": code,
                    "market_cap": 1e9,
                    "country": 1.0,
                    "size": float(i),
                }
            )
    exposure = pd.DataFrame(exposure_rows)

    result = run_attribution_vwap(
        portfolio_weight=weight,
        portfolio_nav=nav,
        benchmark_weight=weight,
        benchmark_nav=bench_nav,
        factor_exposure=exposure,
        factors=["country", "size"],
        close=close,
        preclose=preclose,
        vwap=vwap,
        min_obs=10,
        calendar=dates,
    )
    daily = result["daily_attribution"]
    assert len(daily) == 2
    first = daily.loc[daily["date"] == dates[1]].iloc[0]
    assert abs(float(first["portfolio_return"]) - day_ret) < 1e-12
    assert abs(float(first["portfolio_recon_return"]) - ((10.5 / 10.0 - 1.0) + (11.0 / 10.5 - 1.0))) < 1e-10
    assert np.isfinite(float(first["unexplained"]))


if __name__ == "__main__":
    test_vwap_attribution_splits_morning_and_afternoon()
    print("all vwap attribution tests passed")
