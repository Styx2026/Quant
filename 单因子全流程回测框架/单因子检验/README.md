# 单因子检验程序

本程序用于对单个 Alpha 因子做全市场检验与十分层回测。因子缺失的股票**不做填充**，也不进入后续任何计算。

## 1. 输入

| 输入 | 说明 |
| --- | --- |
| 信号生成日期 | 因子截面所在交易日。未提供时，使用 alpha 的日期索引。 |
| Alpha 数值 | 每个信号日、每只股票的因子值。 |
| `delay` | 换仓延迟，单位为交易日。 |
| `HORIZON_DAYS` | 持仓时间，单位为交易日。 |
| 行业权重基准 | 每个行业的目标权重，可为静态或随日期变化。 |
| 个股收益序列 | 个股日收益率（小数）。也可改传入收盘价，由程序计算日收益。 |
| 个股市值序列 | 用于统计各分层平均市值。 |
| 行业分类 | 构建行业权重组合所必需。支持静态分类或按日变化的分类。股票代码请保留前导零，例如 `000001`。 |

### 买卖时点

对信号日 \(T\)：

- 买入：\(T + delay\) 的**收盘价**
- 卖出：\(T + delay + HORIZON\_DAYS\) 的**收盘价**
- 持有期收益：\(P_{卖出} / P_{买入} - 1\)

`delay = 0` 表示信号日当天收盘成交；`delay = 1` 表示下一交易日收盘成交。

### 缺失处理

- 某信号日因子值为空的股票：剔除，不填充。
- 行业分类缺失、或持有期收益无法完整计算的股票：同样剔除。
- 上述股票不进入 IC、分层、基准、市值与换手率计算。

## 2. 计算口径

### 2.1 全市场 IC 类指标

在每个信号日，用当期有效股票的因子值与持有期收益计算：

- **IC**：Pearson 相关系数
- **RankIC**：Spearman 秩相关系数
- **ICIR** = \(\mathrm{mean}(IC) / \mathrm{std}(IC) \times \sqrt{252 / g}\)
- **RankICIR** = \(\mathrm{mean}(RankIC) / \mathrm{std}(RankIC) \times \sqrt{252 / g}\)
- **胜率**：RankIC > 0 的期数占比
- **t 值**：默认对 RankIC 序列做 t 检验。若信号间隔短于持仓期（收益重叠），改用 Newey-West t 值，并在结果中注明滞后阶数。

其中 \(g\) 是信号日之间的交易日间隔中位数，一年按 252 个交易日。ICIR / RankICIR 为年化值。t 值仍按样本期数计算，不做年化。

### 2.2 持有起点路径稳健性检验

输入的信号生成日期构成**主路径**。全股票池检验完成后、分层回测开始前，增加一步路径稳健性检验，用来判断因子 IC 是否依赖某一个特定的持有起点。

记主路径信号日为 \(T\)，换仓延迟为 \(delay\)，持仓时间为 \(H=HORIZON\_DAYS\)。

- **主路径（滞后 0 日）**：信号日 \(T\) 生成因子，\(T+delay\) 收盘买入，\(T+delay+H\) 收盘卖出。
- **滞后 \(k\) 日路径**（\(k=1,2,\ldots,H-1\)）：信号日、换仓日和持仓起止都整体后移 \(k\) 个交易日。因子取 \(T+k\) 当天截面，不向后填充；买入日为 \(T+k+delay\) 收盘，卖出日为 \(T+k+delay+H\) 收盘。

也就是说，各条路径使用同一持仓长度，但信号日和持有窗口一起沿交易日历整体后移。这样可以覆盖一个持仓周期内所有可能的信号起点和持有起点。

每条路径只做全股票池检验，计算 IC、ICIR、RankIC、RankICIR、胜率、t 值，结果写入**表 4**。表 4 同时给出主路径结果，以及各路径指标的均值和标准差。若某条路径的 RankIC 与主路径接近、且跨路径标准差较小，说明该因子的预测力对持有起点不敏感。

分层回测、净值、换手率和年度收益**只使用主路径**。

### 2.3 十分层回测

1. 每个信号日，将有效股票按因子值从高到低分成 10 层。**第 1 组为因子最高组**，第 10 组为因子最低组。若因子越小越好，运行时加 `--lower-better`。
2. 每一层的行业权重对齐当期**行业权重基准**。
3. 同一层、同一行业内的个股**等权**。
4. 若某一层缺少基准中的某个行业，则剔除该行业后，把剩余行业权重重新归一。
5. **基准组合**：当期有效股票池，行业权重等于基准，行业内个股等权。
6. **多空组合收益** = 第 1 组收益 − 第 10 组收益。

分层内部还会计算该层的 IC、ICIR、RankIC、RankICIR，写入附表。

每年收益按自然年对日度组合收益复利得到。表 3 给出每一年 10 个分层按收益从高到低的排序（1 表示当年收益最高）。

### 2.4 净值、年化、回撤、夏普

- 信号在买入日收盘建仓，收益从下一交易日起计，至卖出日收盘结束。
- 若持仓期内又出现新信号，各期组合等权叠加（重叠组合）。
- 净值从 1 开始。
- **持仓期年化收益、最大回撤、夏普比**默认针对**多空组合**。表 1 同时给出第 1 组与基准的对应指标，便于对照。
- 年化按 252 个交易日；夏普比默认无风险利率为 0。
- 第 1 组换手率为单边换手：\(0.5 \times \sum_i |w_{new,i} - w_{old,i}|\)。首期相对空仓。

## 3. 输出

结果默认写到 `output/`。

### 表

| 文件 | 内容 |
| --- | --- |
| `表1_全市场绩效.csv` | 全市场 IC、ICIR、RankIC、RankICIR、胜率、t 值、持仓期年化收益、最大回撤、夏普比 |
| `表2_分层每年收益.csv` | 10 个分层、多空组合、基准组合的每年收益 |
| `表3_分层每年收益排序.csv` | 10 个分层每年收益排序 |
| `表4_持有起点路径稳健性.csv` | 主路径及滞后 1 至 HORIZON_DAYS-1 日路径的全股票池 IC 类指标 |
| `附表_分层IC统计.csv` | 各分层 IC / ICIR / RankIC / RankICIR |
| `单因子检验结果.xlsx` | 上述表格与中间序列 |

### 图

| 文件 | 内容 |
| --- | --- |
| `figures/图1_RankIC演化.png` | 全股票池 RankIC 随时间演化 |
| `figures/图2_分层净值曲线.png` | 十分层、多空组合、基准组合净值，初始净值为 1 |
| `figures/图3_分层平均市值.png` | 十分层在回测期内的平均市值 |
| `figures/图4_第一组换手率.png` | 第 1 组换手率随时间演化 |

中间序列一并保存：IC、路径 IC、净值、日收益、分层市值、第 1 组换手率、持有期收益。

## 4. 数据文件格式

程序同时支持**宽表**和**长表**。CSV / Excel / Parquet / pickle 均可。

### 4.1 宽表（推荐）

第一列为日期，其余列为股票代码：

```text
date,000001,000002,000004
2021-01-08,0.12,-0.03,0.44
2021-01-15,0.08,0.01,
```

空值表示该股票当日因子缺失。

### 4.2 长表

```text
date,code,alpha
2021-01-08,000001,0.12
2021-01-08,000002,-0.03
```

收益、价格、市值同样支持这两种格式。

### 4.3 信号日期

单列日期即可：

```text
date
2021-01-08
2021-01-15
```

### 4.4 行业分类

静态：

```text
code,industry
000001,银行
000002,房地产
```

时变长表：`date,code,industry`。时变宽表：日期 × 股票，单元格为行业名称。

### 4.5 行业权重基准

静态：

```text
industry,weight
银行,0.22
食品饮料,0.16
```

时变宽表：第一列为日期，其余列为行业名称，单元格为权重。程序会在每个信号日把权重归一化到和为 1。

权重可以是百分数或小数，只要同一文件内部口径一致即可。

### 4.6 收益口径

`--returns` 必须是**小数日收益**，例如 `0.01` 表示上涨 1%。不要传入 `1.0` 表示 1%。

若手头只有收盘价，使用 `--prices`，不要同时依赖价格再自行换算。

## 5. 运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

### 5.1 用自己的数据

```bash
python factor_test.py ^
  --signal-dates data/signal_dates.csv ^
  --alpha data/alpha.csv ^
  --returns data/returns.csv ^
  --mktcap data/market_cap.csv ^
  --industry data/industry.csv ^
  --industry-weights data/industry_weights.csv ^
  --delay 1 ^
  --horizon 20 ^
  --output output
```

Linux / macOS 把 `^` 换成 `\`。

若只有收盘价：

```bash
python factor_test.py --alpha data/alpha.csv --prices data/prices.csv --mktcap data/market_cap.csv --industry data/industry.csv --industry-weights data/industry_weights.csv --delay 1 --horizon 20 --output output
```

常用参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--delay` | 1 | 换仓延迟（交易日） |
| `--horizon` | 20 | 持仓时间 HORIZON_DAYS |
| `--groups` | 10 | 分层数 |
| `--higher-better` | 开启 | 因子越大越好 |
| `--lower-better` | 关闭 | 因子越小越好 |
| `--rf` | 0 | 年化无风险利率 |
| `--output` | `output` | 输出目录 |

### 5.2 在 Python 中调用

```python
import pandas as pd
from factor_test import FactorTester, save_results

alpha = pd.read_csv("data/alpha.csv", index_col=0, parse_dates=True)
returns = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
mktcap = pd.read_csv("data/market_cap.csv", index_col=0, parse_dates=True)
industry = pd.read_csv("data/industry.csv").set_index("code")["industry"]
industry_weights = pd.read_csv("data/industry_weights.csv", index_col=0, parse_dates=True)
signal_dates = pd.read_csv("data/signal_dates.csv")["date"]

tester = FactorTester(
    alpha=alpha,
    returns=returns,
    market_cap=mktcap,
    industry=industry,
    industry_weights=industry_weights,
    delay=1,
    horizon_days=20,
    signal_dates=signal_dates,
)
result = tester.run()
save_results(result, "output")
print(result.table1)
```

### 5.3 运行示例

```bash
python example_run.py
```

示例会生成约 180 只股票、6 个行业、2021 年起的模拟数据，并在 `output/example/` 写出全部表格和图形。示例因子被设计为对未来收益有一定正向预测力，同时随机缺失约 6% 的因子值，用于核对缺失剔除逻辑。

口径自检：

```bash
python verify_logic.py
```

## 6. 目录结构

```text
单因子检验/
  factor_test.py      检验主程序
  example_run.py      示例数据生成与一键回测
  verify_logic.py     买卖时点、缺失剔除、行业权重的口径核对
  requirements.txt
  README.md
  data/example/       运行示例后生成
  output/example/     运行示例后生成
```

## 7. 注意事项

1. 信号日若不是交易日，会映射到不超过该日的最近交易日。
2. 若 `T + delay + HORIZON_DAYS` 超出收益序列末端，该期信号跳过。路径检验中，滞后 `k` 日路径使用信号日 `T+k`；若 `T + k + delay + HORIZON_DAYS` 超出末端，或 `T+k` 没有因子截面，该期在对应滞后路径上跳过。
3. 持有期内个股日收益缺失时，该股票当期持有期收益记为缺失并剔除；净值计算中，已持仓股票若单日收益缺失，当日按 0 收益处理。
4. 分层市值使用信号日市值，按该层组合权重加权，再对回测期取平均。
5. 表 1 的年化收益、最大回撤、夏普比对应多空组合；第 1 组与基准指标写在同一张表的后续列中。
6. 本程序只做检验与回测统计，不构成投资建议。
