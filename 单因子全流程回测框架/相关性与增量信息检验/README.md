# 相关性与增量信息检验

本程序用于检验一个**新因子**相对一组**组合已有因子**是否提供了额外信息。

检验分两步：

1. **相关性检验**：在每个截面上计算新因子与每个组合已有因子的 RankIC（Spearman 秩相关系数），再对全部截面取平均，得到新因子与每个组合已有因子的平均 RankIC。
2. **增量信息检验**：在每个截面上把新因子对全部组合已有因子做一次多重线性回归，回归残差就是新因子中无法被组合已有因子线性解释的部分，即增量信息。

程序会输出：

- **表1**：新因子与每个组合已有因子的平均 RankIC
- **多重线性回归残差**：每个日期、每只股票上的残差面板

---

## 方法说明

### 1. 截面 RankIC

对每一个交易日 \(t\)，在当日全部有效股票上计算：

\[
\mathrm{RankIC}_{t,j} = \mathrm{Spearman}\bigl(f^{\mathrm{new}}_{t},\, f^{\mathrm{exist}}_{t,j}\bigr)
\]

其中 \(f^{\mathrm{new}}_{t}\) 是新因子在截面 \(t\) 上的取值，\(f^{\mathrm{exist}}_{t,j}\) 是第 \(j\) 个组合已有因子在同一截面上的取值。

同一截面上，并不是每只有新因子的股票都一定有某个组合已有因子。计算新因子与因子 \(j\) 的 RankIC 时，只保留这两个因子都非缺失的股票；任一因子为 `NaN` 或无穷值的股票不进入该次计算。不同组合已有因子的有效样本可以不同。

然后对时间求平均：

\[
\overline{\mathrm{RankIC}}_{j} = \frac{1}{T_j}\sum_{t=1}^{T_j}\mathrm{RankIC}_{t,j}
\]

平均 RankIC 的绝对值越大，说明新因子与该组合已有因子越相似，独立信息越少。

表1同时给出 RankIC 标准差、IR（均值/标准差）、正向占比和有效截面数，便于判断相关关系是否稳定。

### 2. 截面多重线性回归与残差

对每一个交易日 \(t\)，估计：

\[
f^{\mathrm{new}}_{i,t}
=
\alpha_t
+
\sum_{j=1}^{J}\beta_{j,t}\, f^{\mathrm{exist}}_{i,t,j}
+
\varepsilon_{i,t}
\]

残差 \(\varepsilon_{i,t}\) 为新因子的增量信息。后续可以把该残差当作正交化后的新因子，继续做收益预测、IC 检验或组合构建。

多重线性回归要求同一股票同时具备新因子和全部组合已有因子。任一回归变量为 `NaN` 或无穷值的股票不进入该截面回归，也不会产生残差。

默认使用原始因子值做带截距的 OLS。也可以：

- `--standardize`：每个截面先做 z-score 标准化再回归
- `--rank-regress`：每个截面先转成秩再回归

某个截面有效样本数不足时，该截面会被跳过，不进入 RankIC 平均，也不产生残差。

---

## 环境准备

需要 Python 3.9 及以上。

```bash
pip install -r requirements.txt
```

依赖包括 `pandas`、`numpy`、`scipy`、`statsmodels`。读取 Excel 需要 `openpyxl`，读取 parquet 需要 `pyarrow`。

---

## 输入数据

支持 `csv`、`xlsx`、`parquet`。日期列默认名为 `date`，股票代码列默认名为 `code`，可用 `--date-col`、`--code-col` 修改。

同一日期、同一股票只能有一条记录。因子缺失请留空或写成 `NaN`，程序不会用缺失值参与 RankIC 或回归。

### 方式 A：单文件面板

把新因子和组合已有因子放在同一张表里：

| date | code | new_alpha | mom | value | size |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 000001 | 0.12 | -0.30 | 1.05 | 0.44 |
| 2024-01-02 | 000002 | -0.08 | 0.21 | -0.17 | 0.90 |

先运行 `--demo` 生成示例文件后，也可以这样读：

```bash
python factor_incremental_test.py --data data/sample_factors.csv --new-factor new_alpha --old-factors mom,value,size
```

若不写 `--old-factors`，程序会把除日期、代码、新因子以外的数值列全部当作组合已有因子。

### 方式 B：新因子、组合已有因子分文件

新因子文件：

| date | code | new_alpha |
| --- | --- | --- |
| 2024-01-02 | 000001 | 0.12 |

组合已有因子文件：

| date | code | mom | value | size |
| --- | --- | --- | --- | --- |
| 2024-01-02 | 000001 | -0.30 | 1.05 | 0.44 |

`--demo` 也会写出分文件示例。生成之后可以这样读：

```bash
python factor_incremental_test.py --new-factor-file data/sample_new_factor.csv --old-factor-file data/sample_old_factors.csv --new-factor new_alpha --old-factors mom,value,size
```

两个文件按 `date` 和 `code` 做外连接。某只股票只出现在其中一个文件时，缺失的因子记为 `NaN`，后续计算时按缺失值规则剔除。

---

## 运行示例

先用内置示例数据跑通流程：

```bash
python factor_incremental_test.py --demo
```

示例数据包含 60 个交易日、200 只股票、1 个新因子 `new_alpha` 和 3 个组合已有因子 `mom`、`value`、`size`。各因子会随机写入少量缺失值，用来模拟同一截面上并非每只股票都具备全部因子。新因子被构造成与 `mom` 相关较高、与 `value` 轻度相关，并保留一部分独立噪声，因此表1里 `mom` 的平均 RankIC 应明显高于 `size`，回归后仍会留下非零残差。

对自己的数据：

```bash
python factor_incremental_test.py ^
  --data data/your_factors.csv ^
  --new-factor new_alpha ^
  --old-factors mom,value,size ^
  --output-dir output
```

常用参数：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--data` | 合并后面板文件 | 无 |
| `--new-factor-file` | 新因子文件 | 无 |
| `--old-factor-file` | 组合已有因子文件 | 无 |
| `--new-factor` | 新因子列名 | 无 |
| `--old-factors` | 组合已有因子列名，逗号分隔 | 自动识别数值列 |
| `--date-col` | 日期列名 | `date` |
| `--code-col` | 股票代码列名 | `code` |
| `--output-dir` | 输出目录 | `output` |
| `--min-obs` | 单截面最少有效样本数 | `10` |
| `--standardize` | 回归前做截面标准化 | 关闭 |
| `--rank-regress` | 回归前先转秩 | 关闭 |
| `--demo` | 生成示例数据并运行 | 关闭 |

---

## 输出说明

结果默认写到 `output/` 目录，CSV 使用 `utf-8-sig` 编码，可直接用 Excel 打开。

### 表1：`表1_新因子与组合已有因子RankIC.csv`

| 列名 | 含义 |
| --- | --- |
| `new_factor` | 新因子名称 |
| `old_factor` | 组合已有因子名称 |
| `mean_rank_ic` | 各截面 RankIC 的平均值 |
| `abs_mean_rank_ic` | 平均 RankIC 的绝对值 |
| `rank_ic_std` | 截面 RankIC 的标准差 |
| `rank_ic_ir` | `mean_rank_ic / rank_ic_std` |
| `positive_ratio` | RankIC 为正的截面占比 |
| `mean_n_obs` | 有效截面上，该因子对平均使用的股票数 |
| `n_dates` | 参与平均的有效截面数 |

这是程序要求输出的主表。`mean_rank_ic` 就是新因子与该组合已有因子的平均 RankIC。

### 残差：`多重线性回归残差.csv`

| 列名 | 含义 |
| --- | --- |
| `date` | 截面日期 |
| `code` | 股票代码 |
| 新因子列 | 该股票当日的新因子原始值 |
| `fitted` | 组合已有因子线性拟合值 |
| `residual` | 多重线性回归残差，即增量信息 |

每一行对应一个有效的股票-日期样本：该股票在当日同时具备新因子和全部组合已有因子。残差可直接作为正交化后的新因子继续使用。

### 辅助文件

- `截面RankIC明细.csv`：每个截面对每个组合已有因子的 RankIC，以及该因子对实际参与计算的股票数 `n_obs_*`
- `截面回归摘要.csv`：每个截面的样本量、R²、调整 R²、截距、各组合已有因子回归系数、残差标准差；样本不足时 `skipped=True`

控制台会打印表1、有效回归截面数、平均 R² 和平均残差占比 `1 - R^2`。平均 R² 越高，说明组合已有因子对新因子的线性解释越强，增量信息越少。

---

## 结果怎么看

1. 先看表1。若新因子与某个组合已有因子的平均 RankIC 很高，例如绝对值长期大于 0.6 到 0.7，说明两者高度重叠。
2. 再看残差。残差保留了新因子中组合已有因子解释不了的部分。
3. 结合截面回归摘要中的平均 R²：R² 接近 1 表示新因子几乎被组合已有因子张成；R² 较低且残差仍有稳定结构，说明新因子更可能带来增量信息。

本程序完成相关性和正交化残差提取。若还要检验残差对未来收益是否仍有预测力，可把 `多重线性回归残差.csv` 中的 `residual` 作为新因子，再与收益率面板做常规 RankIC 检验。

---

## 目录结构

```text
相关性与增量信息检验/
├── factor_incremental_test.py   # 主程序
├── requirements.txt
├── README.md
├── data/
│   ├── sample_factors.csv       # 运行 --demo 后生成
│   ├── sample_new_factor.csv    # 运行 --demo 后生成：新因子
│   └── sample_old_factors.csv   # 运行 --demo 后生成：组合已有因子
└── output/                      # 运行后生成
    ├── 表1_新因子与组合已有因子RankIC.csv
    ├── 截面RankIC明细.csv
    ├── 多重线性回归残差.csv
    └── 截面回归摘要.csv
```
