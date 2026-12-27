"""生成示例数据并运行一期回测。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest import CASH_KEY, run_backtest


def make_sample_panels(n_days: int = 30, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    stocks = ["000001.SZ", "600000.SH", "300001.SZ"]

    close = pd.DataFrame(index=dates, columns=stocks, dtype=float)
    close.iloc[0] = [10.0, 8.0, 20.0]
    returns = pd.DataFrame(0.0, index=dates, columns=stocks)
    for i in range(1, n_days):
        shock = rng.normal(0.0005, 0.015, size=len(stocks))
        returns.iloc[i] = shock
        close.iloc[i] = close.iloc[i - 1] * (1.0 + shock)

    turnover = pd.DataFrame(
        rng.uniform(8e7, 2e8, size=(n_days, len(stocks))),
        index=dates,
        columns=stocks,
    )
    volatility = pd.DataFrame(
        rng.uniform(0.015, 0.03, size=(n_days, len(stocks))),
        index=dates,
        columns=stocks,
    )
    limit_status = pd.DataFrame(0, index=dates, columns=stocks)
    suspended = pd.DataFrame(False, index=dates, columns=stocks)

    # 调仓日 300001.SZ 涨停，次日恢复，用于演示“当日买不进、次日继续买”。
    limit_status.iloc[5, 2] = 1
    return {
        "close": close,
        "returns": returns,
        "turnover": turnover,
        "volatility": volatility,
        "limit_status": limit_status,
        "suspended": suspended,
        "dates": dates,
    }


def main() -> None:
    panels = make_sample_panels()
    dates = panels["dates"]
    t = dates[5]
    result = run_backtest(
        close=panels["close"],
        returns=panels["returns"],
        turnover=panels["turnover"],
        volatility=panels["volatility"],
        limit_status=panels["limit_status"],
        suspended=panels["suspended"],
        rebalance_date=t,
        horizon_days=5,
        initial_weights={
            "000001.SZ": 0.40,
            "600000.SH": 0.40,
            "300001.SZ": 0.10,
            CASH_KEY: 0.10,
        },
        initial_assets=10_000_000.0,
        target_weights={
            "000001.SZ": 0.20,
            "600000.SH": 0.30,
            "300001.SZ": 0.40,
            CASH_KEY: 0.10,
        },
        slippage=0.0005,
        impact_coef=1.0,
    )
    print("调仓日 T:", pd.Timestamp(t).date())
    print("期末日期:", pd.Timestamp(dates[10]).date())
    print("调仓是否完成:", result.rebalance_complete)
    print("完成日期:", None if result.rebalance_complete_date is None else result.rebalance_complete_date.date())
    print("期末总资产:", round(result.end_assets, 2))
    print("当期收益率:", round(result.period_return, 6))
    print("期末权重:")
    print(result.end_weights.to_string())
    print("持仓期每日总资产（不含调仓日）:")
    print(result.daily_assets.to_string())
    print("持仓期每日权重（不含调仓日）:")
    print(result.daily_weights.to_string())
    print("成交记录:")
    if result.trade_log.empty:
        print("(无)")
    else:
        print(result.trade_log.to_string(index=False))
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
