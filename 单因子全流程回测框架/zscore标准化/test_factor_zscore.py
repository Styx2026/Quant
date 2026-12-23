"""截面因子标准化的基础校验。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from factor_zscore import (
    fill_missing_by_industry,
    mad_winsorize,
    neutralize_industry_size,
    process_cross_section,
    standardize_panel,
    zscore_standardize,
)


class FactorZScoreTest(unittest.TestCase):
    def test_mad_winsorize_clips_extremes(self) -> None:
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, np.nan])
        clipped = mad_winsorize(series, n_mad=5.0)
        dm = 3.0
        dm1 = 1.0
        self.assertAlmostEqual(clipped.iloc[4], dm + 5.0 * dm1)
        self.assertTrue(np.isnan(clipped.iloc[5]))
        self.assertAlmostEqual(clipped.iloc[0], 1.0)

    def test_fill_missing_by_industry_mean(self) -> None:
        factor = pd.Series([1.0, 3.0, np.nan, 10.0, np.nan])
        industry = pd.Series(["A", "A", "A", "B", "B"])
        filled = fill_missing_by_industry(factor, industry)
        self.assertAlmostEqual(filled.iloc[2], 2.0)
        self.assertAlmostEqual(filled.iloc[4], 10.0)

    def test_neutralize_removes_industry_and_size(self) -> None:
        rng = np.random.default_rng(0)
        n = 60
        industry = pd.Series(["银行"] * 20 + ["医药"] * 20 + ["电子"] * 20)
        mktcap = pd.Series(rng.lognormal(10, 0.5, n))
        noise = rng.normal(0, 0.1, n)
        factor = (
            industry.map({"银行": 1.0, "医药": 2.0, "电子": 3.0}).astype(float)
            + 0.8 * np.log(mktcap)
            + noise
        )
        residual = neutralize_industry_size(factor, industry, mktcap)
        self.assertLess(abs(residual.corr(np.log(mktcap))), 0.15)
        industry_mean = residual.groupby(industry).mean().abs().max()
        self.assertLess(industry_mean, 0.05)

    def test_zscore_mean_std(self) -> None:
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = zscore_standardize(series, ddof=1)
        self.assertAlmostEqual(float(z.mean()), 0.0, places=10)
        self.assertAlmostEqual(float(z.std(ddof=1)), 1.0, places=10)

    def test_optional_missing_fill(self) -> None:
        df = pd.DataFrame(
            {
                "行业": ["A", "A", "A", "B", "B", "B"],
                "市值": [10.0, 12.0, 11.0, 20.0, 22.0, 21.0],
                "因子": [1.0, np.nan, 1.2, 2.0, 2.1, 1.9],
            }
        )
        with_fill = process_cross_section(
            df, factor_cols=["因子"], industry_col="行业", mktcap_col="市值", fill_missing=True
        )
        without_fill = process_cross_section(
            df, factor_cols=["因子"], industry_col="行业", mktcap_col="市值", fill_missing=False
        )
        self.assertFalse(np.isnan(with_fill.loc[1, "因子"]))
        self.assertTrue(np.isnan(without_fill.loc[1, "因子"]))

    def test_panel_groupby_date(self) -> None:
        df = pd.DataFrame(
            {
                "日期": ["2024-01-31"] * 6 + ["2024-02-29"] * 6,
                "股票代码": [f"{i:06d}" for i in range(12)],
                "行业": (["A", "A", "A", "B", "B", "B"] * 2),
                "市值": [10, 12, 11, 20, 22, 21, 13, 14, 15, 23, 24, 25],
                "因子": [1.0, 1.1, 0.9, 2.0, 2.2, 1.8, 1.5, 1.6, 1.4, 2.5, 2.6, 2.4],
            }
        )
        result = standardize_panel(
            df,
            date_col="日期",
            stock_col="股票代码",
            factor_cols=["因子"],
            industry_col="行业",
            mktcap_col="市值",
        )
        self.assertIn("因子_zscore", result.columns)
        for _, group in result.groupby("日期"):
            z = group["因子_zscore"]
            self.assertAlmostEqual(float(z.mean()), 0.0, places=8)
            self.assertAlmostEqual(float(z.std(ddof=1)), 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
