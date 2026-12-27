# 因子衰减分析

本程序根据股票每日收益和因子值，计算不同滞后期上的截面 RankIC，再汇总平均 RankIC 与 RankICIR，并输出两张图：

1. **图一**：RankIC 随滞后期 `k` 的演化，并标出 RankIC 半衰期  
2. **图二**：RankICIR 随滞后期 `k` 的演化

---

## 1. 输入

程序需要三类输入：

| 输入 | 说明 |
| --- | --- |
| 股票每天的收益 | 日收益率面板 |
| 因子值 | 与收益对齐的因子面板 |
| `kmax` | 最大滞后期，程序计算 `k = 1, 2, ..., kmax` |

### 1.1 宽表 CSV / Excel

第一列为日期，其余列为股票代码。因子文件与收益文件的日期、股票代码需要能对齐。

`factor.csv` 示例：

```csv
date,000001,000002,000003
2024-01-02,0.12,-0.03,0.08
2024-01-03,0.10,,0.05
```

`returns.csv` 示例：

```csv
date,000001,000002,000003
2024-01-02,0.011,-0.004,0.002
2024-01-03,-0.006,0.003,
```

空单元格、缺失值会按 `NaN` 处理。

### 1.2 长表 CSV / Excel

因子和收益可以分成两个长表，也可以放在同一个长表里。

分开提供时：

```csv
date,code,factor
2024-01-02,000001,0.12
2024-01-02,000002,-0.03
```

```csv
date,code,ret
2024-01-02,000001,0.011
2024-01-02,000002,-0.004
```

放在同一个文件时：

```csv
date,code,factor,ret
2024-01-02,000001,0.12,0.011
2024-01-02,000002,-0.03,-0.004
```

可识别的列名包括：

- 日期：`date` / `trade_date` / `日期` / `交易日`
- 股票：`code` / `stock` / `symbol` / `股票代码`
- 因子：`factor` / `因子` / `因子值`
- 收益：`ret` / `return` / `收益` / `收益率`

也支持 `.xlsx`、`.xls`、`.parquet`。

---

## 2. 计算方法

### 2.1 截面 RankIC(k)

在每个交易日 `t` 的截面上：

\[
\mathrm{RankIC}_t(k)=\mathrm{Corr}\big(\mathrm{rank}(f_t),\ \mathrm{rank}(r_{t+k})\big)
\]

也就是因子截面排名与未来收益截面排名的 Spearman 相关系数。

默认情况下，`r_{t+k}` 表示第 `t+k` 个交易日的日收益。若需要从 `t+1` 到 `t+k` 的累计收益，可加参数 `--return-mode cumulative`。

`k` 按交易日对齐：对日期序列做 `shift(-k)`，因此 `k=1` 对应下一交易日。

### 2.2 NaN 处理

计算某个截面、某个 `k` 的 RankIC 时：

- 因子值为 `NaN` 的股票不进入该次计算
- 对应未来收益为 `NaN` 的股票不进入该次计算
- 只使用因子和收益同时有效的股票
- 有效股票数少于 `--min-obs`（默认 5）时，该日 RankIC 记为 `NaN`，不进入后续平均和 RankICIR

因此停牌、未上市、因子缺失都不会污染相关系数。

### 2.3 平均 RankIC 与 RankICIR

对每个 `k`，先得到日度序列 \(\mathrm{RankIC}_t(k)\)，再计算：

\[
\overline{\mathrm{RankIC}}(k)=\mathrm{mean}_t\big(\mathrm{RankIC}_t(k)\big)
\]

\[
\mathrm{RankICIR}(k)=\frac{\overline{\mathrm{RankIC}}(k)}{\mathrm{std}_t\big(\mathrm{RankIC}_t(k)\big)}
\]

标准差使用样本标准差（`ddof=1`）。每个 `k` 对应一个全样本 RankICIR，图二据此画出 RankICIR 随 `k` 的折线。

### 2.4 RankIC 半衰期

**RankIC 半衰期** 指 RankIC 衰减到初始水平一半所需的滞后期。以 `k=1` 的 RankIC 为基准，半衰期阈值定义为：

\[
\mathrm{target}=\frac{1}{2}\mathrm{RankIC}(1)
\]

在折线上寻找首次到达该阈值的位置。若落在两个整数 `k` 之间，则做线性插值。图一用水平虚线标出半衰期，红字标注写成 `RankIC=xxx, k=xxx`，分别填入半衰期对应的 RankIC 与滞后期。若在 `kmax` 内尚未到达半衰期，图中会给出说明。

---

## 3. 运行方法

### 3.1 安装依赖

```bash
pip install -r requirements.txt
```

### 3.2 使用自己的数据

宽表或两个长表：

```bash
python factor_decay.py --factor factor.csv --returns returns.csv --kmax 20
```

单个长表：

```bash
python factor_decay.py --data data.csv --kmax 20
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--kmax` | 必填 | 最大滞后期 |
| `--output` | `output` | 结果输出目录 |
| `--min-obs` | `5` | 截面最少有效股票数 |
| `--return-mode` | `point` | `point` 或 `cumulative` |
| `--show` | 关闭 | 计算后弹出图窗 |

### 3.3 示例数据

没有现成数据时，可直接跑示例：

```bash
python factor_decay.py --demo --kmax 20
```

示例会生成 `sample/factor.csv`、`sample/returns.csv`、`sample/data_long.csv`，并在 `output/` 写出结果。示例数据里人为加入了随 `k` 减弱的预测力，以及少量缺失值，便于检查衰减曲线和 NaN 处理。仓库不预存这些文件。

生成之后，也可以直接读取这些文件：

```bash
python factor_decay.py --factor sample/factor.csv --returns sample/returns.csv --kmax 20
python factor_decay.py --data sample/data_long.csv --kmax 20
```

---

## 4. 输出

默认写到 `output/`：

| 文件 | 内容 |
| --- | --- |
| `fig1_rankic_decay.png` | 图一：RankIC 随 `k` 的折线，标出 RankIC 半衰期 |
| `fig2_rankicir_decay.png` | 图二：RankICIR 随 `k` 的折线 |
| `rankic_summary.csv` | 每个 `k` 的平均 RankIC、标准差、RankICIR、有效天数 |
| `rankic_series.csv` | 每个交易日、每个 `k` 的截面 RankIC |
| `summary.json` | 样本区间、半衰期、输出路径等摘要 |

控制台会打印同样的汇总表，以及 RankIC 半衰期对应的 `k`。

---

## 5. 结果怎么读

- 图一从左到右若整体下降，说明因子对更远期收益的排序能力在减弱。
- RankIC 半衰期越小，因子衰减越快，更适合短持有期。
- 图二从左到右若整体下降，说明因子 RankIC 的稳定性也随滞后期减弱。
- 图二的 RankICIR 与 `rankic_summary.csv` 中的 `rankicir` 列一致。
