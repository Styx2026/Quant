# -*- coding: utf-8 -*-
"""生成示例数据并运行单因子检验。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from factor_test import FactorTester, save_results, print_summary

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "example"
OUTPUT_DIR = ROOT / "output" / "example"


def generate_example_data(
    n_stocks: int = 180,
    n_days: int = 780,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2021-01-04", periods=n_days)
    industries = ["银行", "食品饮料", "医药", "电子", "计算机", "机械"]
    stocks = [f"{i:06d}" for i in range(1, n_stocks + 1)]
    stock_industry = pd.Series(
        [industries[i % len(industries)] for i in range(n_stocks)],
        index=stocks,
        name="industry",
    )

    # 行业权重基准：随时间缓慢变化
    base_w = np.array([0.22, 0.16, 0.18, 0.16, 0.14, 0.14], dtype=float)
    weight_rows = []
    for i, dt in enumerate(calendar):
        noise = rng.normal(0, 0.005, size=len(industries))
        w = np.clip(base_w + noise + 0.01 * np.sin(i / 60.0), 0.05, None)
        w = w / w.sum()
        weight_rows.append(w)
    industry_weights = pd.DataFrame(weight_rows, index=calendar, columns=industries)

    # 市值：对数正态，行业有差异
    ind_cap_scale = {
        "银行": 8e10,
        "食品饮料": 4e10,
        "医药": 2.5e10,
        "电子": 2e10,
        "计算机": 1.5e10,
        "机械": 1.2e10,
    }
    cap0 = np.array([ind_cap_scale[stock_industry[s]] * rng.lognormal(0, 0.45) for s in stocks])
    cap = pd.DataFrame(index=calendar, columns=stocks, dtype=float)
    cap.iloc[0] = cap0
    for t in range(1, n_days):
        cap.iloc[t] = cap.iloc[t - 1] * np.exp(rng.normal(0.0002, 0.01, size=n_stocks))

    # 潜在得分缓慢变化，并驱动未来收益，使示例因子具备可检验的正向预测力
    latent = pd.DataFrame(
        rng.normal(0, 1, size=(n_days, n_stocks)),
        index=calendar,
        columns=stocks,
    )
    for t in range(1, n_days):
        latent.iloc[t] = 0.92 * latent.iloc[t - 1] + rng.normal(0, 0.35, size=n_stocks)

    daily_rets = pd.DataFrame(index=calendar, columns=stocks, dtype=float)
    mkt = rng.normal(0.00025, 0.011, size=n_days)
    for t in range(n_days):
        idio = rng.normal(0, 0.016, size=n_stocks)
        # 当日收益部分取决于前一日潜在得分，避免用未来信息
        prev = latent.iloc[t - 1].to_numpy() if t > 0 else np.zeros(n_stocks)
        daily_rets.iloc[t] = 0.0011 * prev + idio + mkt[t]

    prices = (1.0 + daily_rets.fillna(0.0)).cumprod() * 10.0

    # 信号：每周最后一个交易日
    signal_dates = pd.Series(calendar, index=calendar).groupby(calendar.to_period("W")).max()
    signal_dates = pd.DatetimeIndex(signal_dates.values)

    # 路径检验会把信号日整体后移，因此因子需要覆盖每个交易日
    alpha = pd.DataFrame(index=calendar, columns=stocks, dtype=float)
    for dt in calendar:
        raw = latent.loc[dt] + pd.Series(rng.normal(0, 0.55, size=n_stocks), index=stocks)
        # 随机缺失约 6%，检验“缺失不填充”
        miss = rng.random(n_stocks) < 0.06
        raw[miss] = np.nan
        alpha.loc[dt] = raw

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(signal_dates, name="date").to_csv(DATA_DIR / "signal_dates.csv", index=False, encoding="utf-8-sig")
    alpha.to_csv(DATA_DIR / "alpha.csv", encoding="utf-8-sig")
    daily_rets.to_csv(DATA_DIR / "returns.csv", encoding="utf-8-sig")
    prices.to_csv(DATA_DIR / "prices.csv", encoding="utf-8-sig")
    cap.to_csv(DATA_DIR / "market_cap.csv", encoding="utf-8-sig")
    industry_out = stock_industry.rename_axis("code").reset_index()
    industry_out["code"] = industry_out["code"].astype(str)
    industry_out.to_csv(DATA_DIR / "industry.csv", index=False, encoding="utf-8-sig")
    industry_weights.to_csv(DATA_DIR / "industry_weights.csv", encoding="utf-8-sig")

    return {
        "signal_dates": signal_dates,
        "alpha": alpha,
        "returns": daily_rets,
        "market_cap": cap,
        "industry": stock_industry,
        "industry_weights": industry_weights,
    }


def main() -> None:
    data = generate_example_data()
    tester = FactorTester(
        alpha=data["alpha"],
        returns=data["returns"],
        market_cap=data["market_cap"],
        industry=data["industry"],
        industry_weights=data["industry_weights"],
        delay=1,
        horizon_days=20,
        signal_dates=data["signal_dates"],
        n_groups=10,
        higher_better=True,
    )
    result = tester.run()
    save_results(result, OUTPUT_DIR)
    print_summary(result)
    print(f"\n示例数据: {DATA_DIR}")
    print(f"检验结果: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
