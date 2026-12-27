# 截面因子 z-score 标准化

对每个截面日期上的个股因子，依次做中位数去极值、可选缺失值处理、行业市值中性化和 z-score 标准化，输出近似服从 `N(0, 1)` 的因子暴露。

## 处理流程

对第 `T` 期、每一个因子单独计算：

### 1. 中位数去极值

设第 `T` 期某因子在所有个股上的暴露度序列为 `Di`：

- `DM`：`Di` 的中位数
- `DM1`：`|Di - DM|` 的中位数

则：

- 所有大于 `DM + 5 * DM1` 的数重设为 `DM + 5 * DM1`
- 所有小于 `DM - 5 * DM1` 的数重设为 `DM - 5 * DM1`

缺失值不参与中位数计算，去极值后仍保持缺失。若 `DM1 = 0`（序列几乎没有离散度），则不做截断。

### 2. 缺失值处理（可选）

得到去极值后的因子暴露度序列后，将因子暴露度缺失的地方设为**行业相同个股的平均值**。

- 默认开启
- 关闭后，缺失因子会进入后续步骤并保持缺失
- 若某行业该因子全部缺失，或个股行业本身缺失，则无法填充，仍记为缺失

### 3. 行业市值中性化

将填充缺失值后的因子暴露度，对**行业哑变量**和**取对数后的市值**做线性回归，取残差作为新的因子暴露度：

```text
factor = a + Σ b_k * IndustryDummy_k + c * ln(市值) + residual
```

回归带截距，并去掉一个行业哑变量以避免完全共线性。因子、行业、市值任一缺失，或市值非正的个股，不进入回归，残差记为缺失。

### 4. 标准化

将中性化处理后的因子暴露度序列减去其现在的均值、除以其标准差，得到一个新的近似服从 `N(0, 1)` 分布的序列：

```text
z = (x - mean(x)) / std(x)
```

默认使用样本标准差（自由度 `ddof = 1`）。有效样本的均值约为 0、标准差约为 1。

## 输入

支持 `csv` / `xlsx` / `xls`。每一行是一只股票在某个截面日期上的记录，至少包含：

| 字段 | 默认列名 | 说明 |
| --- | --- | --- |
| 截面日期 | `日期` | 同一日期构成一个截面 |
| 个股代码 | `股票代码` | 可选；存在时会写入输出 |
| 个股因子 | 自动识别或手动指定 | 可同时处理多个因子 |
| 行业 | `行业` | 行业分类，用于缺失填充和行业中性化 |
| 市值 | `市值` | 原始市值，程序内部取自然对数 |

示例：

```csv
日期,股票代码,行业,市值,因子A,因子B
2024-01-31,000001,银行,1200.5,0.32,1.10
2024-01-31,000002,医药,860.0,,0.85
2024-01-31,000003,电子,540.2,1.25,
```

## 输出

输出与输入对应的标准化结果。默认保留原始因子，并新增 `{因子名}_zscore` 列，例如：

```csv
日期,股票代码,行业,市值,因子A,因子B,因子A_zscore,因子B_zscore
```

每个截面日期、每个因子的 `*_zscore` 列，在有效样本上均值约为 0、标准差约为 1。

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 命令行

先生成示例数据：

```bash
python generate_sample.py
```

默认开启缺失值填充：

```bash
python main.py -i sample_input.csv -o sample_output.csv --factor-cols 因子A 因子B
```

关闭缺失值处理：

```bash
python main.py -i sample_input.csv -o sample_output.csv --factor-cols 因子A 因子B --no-fill-missing
```

指定列名、去极值倍数，并且不保留原始因子：

```bash
python main.py ^
  -i input.xlsx ^
  -o output.csv ^
  --date-col 日期 ^
  --stock-col 股票代码 ^
  --industry-col 行业 ^
  --mktcap-col 市值 ^
  --factor-cols ROE EP ^
  --n-mad 5 ^
  --drop-raw
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `-i / --input` | 输入文件 |
| `-o / --output` | 输出文件 |
| `--factor-cols` | 因子列名；省略时自动使用其余数值列 |
| `--fill-missing` | 开启缺失值处理（默认） |
| `--no-fill-missing` | 关闭缺失值处理 |
| `--n-mad` | 去极值倍数，默认 `5` |
| `--ddof` | 标准差自由度，默认 `1` |
| `--drop-raw` | 输出中不保留原始因子列 |

### Python 调用

```python
import pandas as pd
from factor_zscore import standardize_panel

df = pd.read_csv("sample_input.csv")
result = standardize_panel(
    df,
    date_col="日期",
    stock_col="股票代码",
    factor_cols=["因子A", "因子B"],
    industry_col="行业",
    mktcap_col="市值",
    fill_missing=True,   # False 表示跳过缺失值处理
)
result.to_csv("sample_output.csv", index=False, encoding="utf-8-sig")
```

单截面也可以直接调用 `process_cross_section()`。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `factor_zscore.py` | 核心算法：去极值、缺失填充、中性化、标准化 |
| `main.py` | 命令行入口 |
| `generate_sample.py` | 生成示例输入 `sample_input.csv` |
| `test_factor_zscore.py` | 基础功能校验 |
| `requirements.txt` | 依赖 |
| `README.md` | 使用说明 |

## 校验

```bash
python test_factor_zscore.py
```

校验内容包括：极值截断、同行业均值填充、中性化后与行业/市值的相关性下降、标准化后均值和标准差，以及缺失值处理开关。
