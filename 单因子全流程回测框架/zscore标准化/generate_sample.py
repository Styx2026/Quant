"""生成示例截面数据，便于直接运行标准化程序。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_sample(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = ["2024-01-31", "2024-02-29"]
    industries = ["银行", "医药", "电子", "食品"]
    rows = []

    for date in dates:
        for i in range(40):
            industry = industries[i % len(industries)]
            mktcap = float(rng.lognormal(mean=10.0, sigma=0.8))
            factor_a = float(rng.normal(loc=0.0, scale=1.0) + 0.15 * np.log(mktcap))
            factor_b = float(rng.normal(loc=1.0, scale=0.6))
            rows.append(
                {
                    "日期": date,
                    "股票代码": f"{i + 1:06d}",
                    "行业": industry,
                    "市值": round(mktcap, 4),
                    "因子A": round(factor_a, 6),
                    "因子B": round(factor_b, 6),
                }
            )

    df = pd.DataFrame(rows)
    df.loc[0, "因子A"] = 50.0
    df.loc[1, "因子A"] = np.nan
    df.loc[2, "因子B"] = np.nan
    df.loc[41, "因子A"] = -40.0
    df.loc[42, "因子B"] = np.nan
    return df


def main() -> None:
    output = Path(__file__).resolve().parent / "sample_input.csv"
    df = build_sample()
    df.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"示例数据已写入: {output}")


if __name__ == "__main__":
    main()
