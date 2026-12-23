# A 股单期调仓回测

本程序计算一次调仓持有期内的组合净值变化。期初定义为调仓日 **T 收盘（调仓前）**，期末定义为 **T+HORIZON_DAYS 收盘**。输出期末权重（含现金）、期末总资产，以及持仓期每日权重（含现金）和每日总资产。持仓期不含调仓日当天，日期为 T+1 至 T+HORIZON_DAYS。

## 时间轴

1. 期初：T 日收盘，组合仍是给定的期初权重与期初总资产。
2. T 日收盘开始尝试调仓到目标权重。
3. 之后每个交易日先按当日收益率更新持仓，再在收盘检查尚未完成的股票是否仍需继续调仓。
4. 一只股票完成调仓后冻结持股。T 日因涨停、跌停、停牌或卖出受阻而没买满的股票，T+1、T+2 … 继续调仓，直到该股票完成或到达期末。
5. 期末：T+HORIZON_DAYS 日收盘。若当日仍有股票未完成调仓，收盘后仍会再尝试一次，然后输出期末状态。
6. 已冻结的股票在后续持有期内不再交易，持股数量保持不变，权重随涨跌自然变化。

T 日当天的收益率不计入本期，因为期初已经是 T 日收盘。计入本期的收益是 T+1 至 T+HORIZON_DAYS 的每日收益。

## 输入

行情表均为 `pandas.DataFrame`：行索引为交易日，列为股票代码。

| 输入 | 含义 |
| --- | --- |
| `close` | 每日收盘价 |
| `returns` | 每日收益率，简单收益，小数。例如 1% 记为 `0.01` |
| `turnover` | 每日成交额 |
| `volatility` | 过去 20 个交易日波动率，**不含当日**。冲击成本按**日波动率**计算，请传入 20 日收益率标准差，不要传入年化波动率 |
| `limit_status` | 收盘是否涨跌停。`1`=涨停，`-1`=跌停，`0`=正常 |
| `suspended` | 是否停牌。`True`/`1` 为停牌 |
| `rebalance_date` | 调仓日 T，必须是交易日历中的日期 |
| `horizon_days` | 持仓天数 `HORIZON_DAYS` |
| `initial_weights` | 期初权重，必须包含现金，键名为 `CASH`，权重之和为 1 |
| `initial_assets` | 期初总资产 |
| `target_weights` | 目标权重，必须包含 `CASH`，权重之和为 1 |
| `slippage` | 滑点费率，买卖双边都按该费率计 |
| `impact_coef` | 冲击成本系数，默认 `1.0` |

`limit_status` 必须区分涨停和跌停，因为规则是涨停无法买入、跌停无法卖出。只给“是否涨跌停”的布尔值不够。

命令行读取 CSV 时，行情文件第一列为日期，其余列为股票代码。权重文件可以是两列 CSV（代码, 权重），或 JSON 对象。现金键名必须是 `CASH`。

## 交易规则

- 涨停：当日不能买入该股票，仍可卖出。
- 跌停：当日不能卖出该股票，仍可买入。
- 停牌：当日不能交易该股票。停牌日收益率按 0 处理。
- 收盘价缺失或非正、成交额缺失或非正：当日视为不可交易。
- 先卖后买。卖出所得现金用于后续买入。
- 现金不足时，按同一比例压缩尚未完成股票的买单。若现金不足是因为涨跌停或停牌导致该卖的没卖出，这些未买满的股票留到后续交易日；若只是交易成本占用了现金，则按当日可支付金额完成买入，并冻结这些股票。
- 不允许卖空，不允许现金为负。
- 现金默认收益率为 0。
- 已完成调仓的股票按单只冻结。后续交易日只处理尚未完成的股票，不再为已冻结股票的价格漂移重新下单。

尚未完成股票的调仓目标按**当日调仓前总资产 × 目标权重**计算。因此这些股票在后续交易日会按最新净值重新计算缺口，继续向目标权重靠拢。

## 交易成本

每笔成交金额上的成本由三部分相加：固定费率、滑点、冲击成本。

### 固定费率

沪深 A 股手续费。主板、创业板、科创板这几项相同。

- 券商佣金取常见的万 2.5，其中已经包含经手费 0.00341% 和证管费 0.002%。
- 过户费 0.001% 按沪市在佣金外单列。深市过户费通常含在佣金报价里，同样报万 2.5 时买入少 0.1bp。本回测按下面统一公式计费，不按交易所拆开。
- 印花税只在卖出收取，费率是法定 0.1% 减半后的 0.05%。
- 每笔佣金不足 5 元按 5 元。本回测按权重和成交金额计费，不按委托笔数收取这 5 元。

```text
BROKER_COMMISSION = 0.00025
TRANSFER_FEE      = 0.00001
STAMP_TAX         = 0.0005
BUY_COMMISSION    = BROKER_COMMISSION + TRANSFER_FEE   # 0.00026
SELL_COMMISSION   = BUY_COMMISSION + STAMP_TAX         # 0.00076
```

### 滑点

```text
滑点成本 = 成交金额 × slippage
```

### 冲击成本

根据该股票**当日成交额**和**当日给出的 20 日波动率**估计，采用平方根冲击：

```text
冲击费率 = impact_coef × volatility × sqrt(成交金额 / 当日成交额)
冲击成本 = 成交金额 × 冲击费率
```

成交金额相对当日成交额越大、波动率越高，冲击成本越高。`impact_coef` 默认 1.0，可按研究口径调整。

### 单笔总费用

```text
买入成本 = 成交金额 × (BUY_COMMISSION + slippage + 冲击费率)
卖出成本 = 成交金额 × (SELL_COMMISSION + slippage + 冲击费率)
```

买入时现金减少 `成交金额 + 买入成本`，卖出时现金增加 `成交金额 - 卖出成本`。成本从总资产中扣除。

## 输出

主输出：

- 期末权重，含 `CASH`，各项之和为 1
- 期末总资产
- 持仓期每日权重 `daily_weights`：不含调仓日 T，覆盖 T+1 至 T+HORIZON_DAYS；每行含各股票和 `CASH`，当日权重之和为 1
- 持仓期每日总资产 `daily_assets`：与 `daily_weights` 同一日期索引

每日快照取当日收盘状态：先按当日收益率更新持仓，若当日仍需继续调仓，再计入当日成交和交易成本。因此最后一天的权重、总资产分别等于期末权重、期末总资产。

程序还会给出当期收益率、调仓是否完成、完成日期和成交明细，便于核对。命令行默认打印 JSON，内容包括期末权重、期末总资产、持仓期每日权重和每日总资产。

## 使用方法

安装依赖：

```bash
pip install -r requirements.txt
```

在 Python 中调用：

```python
import pandas as pd
from backtest import run_backtest

result = run_backtest(
    close=close,
    returns=returns,
    turnover=turnover,
    volatility=volatility,
    limit_status=limit_status,
    suspended=suspended,
    rebalance_date="2024-01-08",
    horizon_days=5,
    initial_weights={"000001.SZ": 0.4, "600000.SH": 0.4, "300001.SZ": 0.1, "CASH": 0.1},
    initial_assets=10_000_000,
    target_weights={"000001.SZ": 0.2, "600000.SH": 0.3, "300001.SZ": 0.4, "CASH": 0.1},
    slippage=0.0005,
)

print(result.end_weights)
print(result.end_assets)
print(result.daily_weights)
print(result.daily_assets)
```

命令行：

```bash
python backtest.py ^
  --data-dir data ^
  --rebalance-date 2024-01-08 ^
  --horizon-days 5 ^
  --initial-assets 10000000 ^
  --slippage 0.0005 ^
  --initial-weights initial_weights.csv ^
  --target-weights target_weights.csv
```

`--data-dir` 目录中需要有：

```text
close.csv
returns.csv
turnover.csv
volatility.csv
limit_status.csv
suspended.csv
```

运行内置示例：

```bash
python example.py
```

运行测试：

```bash
python test_backtest.py
```

## 文件

| 文件 | 说明 |
| --- | --- |
| `backtest.py` | 回测引擎与命令行入口 |
| `example.py` | 合成数据示例 |
| `test_backtest.py` | 交易约束与成本测试 |
| `requirements.txt` | 依赖 |
| `README.md` | 说明文档 |
