# -*- coding: utf-8 -*-
"""核对买卖时点、缺失剔除与行业权重口径。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_test import FactorTester, industry_weighted_equal_stock_weights


def test_forward_timing_and_missing() -> None:
    calendar = pd.bdate_range("2024-01-02", periods=8)
    stocks = [f"S{i:02d}" for i in range(12)]
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(index=calendar, columns=stocks, dtype=float)
    prices.iloc[0] = 10 + np.arange(12)
    for t in range(1, len(calendar)):
        prices.iloc[t] = prices.iloc[t - 1] * (1.0 + 0.01 * (np.arange(12) + 1) / 12 + rng.normal(0, 0.001, 12))

    returns = prices.pct_change()
    mktcap = pd.DataFrame(100.0, index=calendar, columns=stocks)
    industry = pd.Series({s: ("X" if i < 6 else "Y") for i, s in enumerate(stocks)})
    industry_weights = pd.Series({"X": 0.5, "Y": 0.5})

    signal_dates = [calendar[0]]
    alpha = pd.DataFrame(index=calendar, columns=stocks, dtype=float)
    values = np.linspace(1.0, 0.1, 12)
    values[-1] = np.nan  # 最后一只因子缺失，必须剔除
    for dt in calendar:
        alpha.loc[dt] = values

    tester = FactorTester(
        alpha=alpha,
        returns=returns,
        market_cap=mktcap,
        industry=industry,
        industry_weights=industry_weights,
        delay=1,
        horizon_days=2,
        signal_dates=signal_dates,
        n_groups=2,
    )
    result = tester.run()

    # 信号日 T=calendar[0]，delay=1 -> 买入 calendar[1]，horizon=2 -> 卖出 calendar[3]
    buy, sell = calendar[1], calendar[3]
    expected = prices.loc[sell] / prices.loc[buy] - 1.0
    fwd = tester._forward_return(buy, sell)
    for code in stocks:
        assert np.isclose(fwd[code], expected[code]), (code, fwd[code], expected[code])

    assert result.ic_series.iloc[0]["n_stocks"] == 11
    assert result.ic_series.iloc[0]["buy_date"] == buy
    assert result.ic_series.iloc[0]["sell_date"] == sell
    assert result.nav.iloc[0].eq(1.0).all()
    # HORIZON_DAYS=2 时，路径为滞后 0 日（主路径）和滞后 1 日
    assert list(result.table4.index[:2]) == ["主路径", "滞后1日"]
    assert np.isclose(result.table4.loc["主路径", "RankIC"], result.table1.loc["全市场", "RankIC"])
    # 滞后 1 日：信号日、买入日、卖出日都整体后移 1 个交易日
    lag_snap = tester._prepare_universe(calendar[0], lag=1)
    assert lag_snap is not None
    assert lag_snap["path_signal_date"] == calendar[1]
    assert lag_snap["buy_date"] == calendar[2]
    assert lag_snap["sell_date"] == calendar[4]
    lag_fwd = tester._forward_return(calendar[2], calendar[4])
    lag_alpha = alpha.loc[calendar[1]].drop(labels=[stocks[-1]])
    expected_rankic = lag_alpha.corr(lag_fwd.reindex(lag_alpha.index), method="spearman")
    assert np.isclose(result.path_ic_series.loc[calendar[0], "滞后1日_RankIC"], expected_rankic)
    print("timing/missing check passed")
    print(result.period_returns.iloc[0].to_string())


def test_industry_weights() -> None:
    members = ["A", "B", "C"]
    industry = pd.Series({"A": "X", "B": "X", "C": "Y"})
    industry_w = pd.Series({"X": 0.7, "Y": 0.3})
    w = industry_weighted_equal_stock_weights(members, industry, industry_w)
    assert np.isclose(w["A"], 0.35)
    assert np.isclose(w["B"], 0.35)
    assert np.isclose(w["C"], 0.30)
    industry_w2 = pd.Series({"X": 0.5, "Y": 0.3, "Z": 0.2})
    w2 = industry_weighted_equal_stock_weights(members, industry, industry_w2)
    assert np.isclose(w2.sum(), 1.0)
    assert np.isclose(w2["C"], 0.3 / 0.8)
    print("industry weight check passed")


if __name__ == "__main__":
    test_forward_timing_and_missing()
    test_industry_weights()
    print("all checks passed")
