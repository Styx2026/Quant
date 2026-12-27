# 单因子全流程框架

本目录把已经写好的子程序串成一条研究流程。初始行情已经输入、原始 alpha 已经初步计算之后，从这里开始跑。

流程顺序：

1. 单因子构造：去极值、行业市值中性化、z-score
2. 先算衰减和半衰期，再据此决定持仓天数，期限扫描只作对照
3. 单因子检验
4. 相关性和增量信息检验
5. 带约束和成本的组合回测
6. 收益归因

各子程序仍可单独运行。全流程只统一输入形状、交易日历，以及 `delay` 和持仓期。

## 统一口径

### 宽表

所有面板都是：

- 行索引：交易日
- 列：股票代码字符串，保留前导零，例如 `000001`

行业可以是静态 `Series`（股票 -> 行业），或时变宽表（日期 x 股票）。行业权重可以是静态 `Series`（行业 -> 权重），或时变宽表（日期 x 行业）。

### 买卖时点

信号日 `T`，延迟 `delay` 个交易日，持仓 `horizon_days` 个交易日：

- 买入：`T + delay` 收盘
- 卖出：`T + delay + horizon_days` 收盘
- 持有期收益：买入次日到卖出日的日收益连乘

`delay = 1` 表示信号日后的下一交易日成交。默认 `rebalance_mode=close`，在调仓日尾盘成交。尾盘和 VWAP 的非最后一期都做到卖出日前一交易日收盘，卖出日只按新一期目标调仓。最后一期做到卖出日收盘。改成 `vwap` 后，组合回测和收益归因改走 VWAP 调仓：全天涨停不能买，全天跌停不能卖，当日成交不超过参与率上限。优化器 IC 也跟这个开关走：尾盘用收盘持有期收益，VWAP 用买入日 VWAP 到卖出日 VWAP 的持有期收益。单因子检验、衰减、期限扫描、增量残差 IC 仍用收盘持有期收益。

组合净值以初始资产为起点 1。首个成交日收盘净值等于当日收盘资产除以初始资产，第一次建仓成本计入首日收益。

几何超额按两边各自连乘成净值后相除：`组合净值 / 基准净值 - 1`。回测会输出组合累计收益、基准累计收益和几何超额随时间演化的图。

基准收益优先读取 `benchmark_returns.csv`。没有这份文件时，用前一日成分权重乘以当日 `close/preclose - 1` 现算。尾盘调仓和 VWAP 调仓共用同一条基准净值。净值首日对齐到当日收盘，收益记 0。`benchmark_index.csv` 只作对照，不进入绩效。

### 样本切分

半衰期和期限扫描只用校准窗口 `decay_start` ~ `decay_end`。单因子检验、增量残差 IC、组合回测和归因只用 `backtest_start` ~ `backtest_end`。

这两段窗口不能设成完全相同。未指定时，程序按交易日把样本前 40% 划给校准，其余划给回测。校准窗口末端的信号，其持有期收益也必须在校准窗口内结束，避免半衰期估计用到回测期收益。

组合优化失败时直接报错并中断程序。优化器默认用回看窗口内已完成信号期的 Pearson IC 均值。窗口为 `[max(T-504, start), T]`，按交易日回看；历史不足 504 个交易日时，从现有最早日期取到当前信号日。某个历史信号必须落在这个窗口内，且卖出日不晚于当前信号日，这一期才算完成。窗口内还没有任何已完成信号期时，仍使用校准窗口 IC。回看天数由 `ic_lookback_days` 设定。尾盘模式下，持有期收益是买入次日到卖出日的收盘收益连乘。VWAP 模式下，持有期收益是买入日 VWAP 到卖出日 VWAP，按上午、下午分段计算。

### 交易日历

`delay`、持仓期平移、收益对齐、归因的 T-1，全部走同一条交易日历。收益日历是基准。因子即使只在信号日有值，也不能拿因子日期和收益日期的交集去做 `shift(-k)`。

## 参数在哪里传

全流程参数集中在 `pipeline/config.py` 的 `PipelineConfig`。默认值也写在这个文件里，例如 `delay`、`horizon_days`、校准窗口、回测窗口、滑点、跟踪误差上限。

传入方式有三种：

1. Python：`PipelineConfig(delay=1, horizon_days=10, ...)`，或直接传字典
2. 命令行：`run_pipeline.py` 里目前开放了 `--delay`、`--horizon`、窗口日期、`--output`、`--risk-model`
3. JSON：`python run_pipeline.py --data-dir data/sample --config config.json`

命令行没有单独列出的参数，改 `PipelineConfig` 或写进 JSON 即可。

## 输入

在 Python 中构造 `MarketData`：

| 字段 | 必需 | 说明 |
| --- | --- | --- |
| `calendar` | 是 | 交易日历 |
| `close` / `returns` | 是 | 收盘价、小数日收益 |
| `alpha` | 是 | 已初步计算的原始因子 |
| `market_cap` | 是 | 市值 |
| `industry` / `industry_weights` | 是 | 行业分类和行业权重基准 |
| `turnover` / `volatility` / `limit_status` / `suspended` | 组合回测建议提供 | 成交额、20 日波动率（包含当日，供回测冲击成本使用）、涨跌停、停牌 |
| `preclose` / `vwap` / `volume` / `limit_status_allday` | VWAP 调仓需要 | 前收盘、当日 VWAP、成交量、全天涨跌停 |
| `benchmark_returns` / `benchmark_weight` | 组合回测需要其一 | 含分红基准收益，或用来现算这条收益的成分股权重 |
| `existing_factors` | 增量检验可选 | 已有因子宽表字典。未提供时，增量检验默认改用 CNE5 风格因子 |
| `volume` / `shares_outstanding` / `listing_days` / `fields` | CNE5 风格构造时尽量提供 | 缺哪一项就跳过对应风格，只用还能算出来的因子 |

默认风险模型和收益归因都使用 CNE5 风格因子，并加上行业。风格暴露按组合优化同一套规则构造：市值加权均值、等权标准差、上市天数判断窗口，停牌日和复牌日收益不进入行情描述子。缺哪一项描述子就跳过对应风格。增量检验在没有已有因子时也用这套风格因子。风险估计里，第 t 日超额收益对第 t-1 日收盘暴露做与组合优化相同的截面回归：市值平方根加权，行业因子收益的市值加权和为 0，回归权重用第 t-1 日收盘市值。停牌日、复牌第一天、当天 ST，以及前一日风格被行业和对数市值补全的股票，不进入当天的因子收益回归。日度因子收益和特质收益会缓存到数据目录下的 `risk_cache/`，换仓窗口重叠时直接复用。组合优化在信号日收盘后进行，协方差、特异风险、风格暴露、行业、基准权重、已有持仓和总资产都用信号日收盘数据。优化器预估冲击成本也用截至信号日收盘的近 20 日平均成交额和信号日波动率。信号日协方差和特异风险按 USE4 的 EWMA、Newey-West 和收缩，由截至信号日的缓存收益估计。收益归因读取同一套因子、因子收益和特质收益：T-1 主动暴露乘 T 日因子收益，再加上特质、现金和未解释残差。首个持仓日前一交易日按现金仓处理，首日建仓成本和当日超额记入未解释残差。

## 运行

封装入口是 `FactorPipeline`。数据可以是 `MarketData`、字段字典，或下面这种统一目录。

```bash
pip install -r requirements.txt
python run_pipeline.py --demo
python -m pipeline --demo
```

自己的数据放到一个目录里。宽表可以是 CSV 或 parquet，第一列是日期，其余列是股票代码。行业文件用 `code,industry`、`date,code,industry` 或日期宽表；行业权重用 `industry,weight` 或日期宽表。`alpha` 应是已经初步计算好的原始因子。

内置演示在内存里生成合成数据，不依赖预先放好的行情文件：

```bash
python run_pipeline.py --demo
```

如果要按数据目录的方式跑同一套示例，先生成 `data/sample/`，或直接把这个目录传给 `--data-dir`。目录不存在时，程序会按同一套规则现场生成：

```bash
python examples/write_sample_data.py
python run_pipeline.py --data-dir data/sample --delay 1
python run_pipeline.py --data-dir data/sample --delay 1 --rebalance-mode vwap --vwap-participation 0.10
```

数据目录较大时，可用 `python precompute_cne5.py --data-dir 数据目录` 把 CNE5 风格预计算到该目录的 `cne5/`。构造规则与组合优化相同，缺的风格会自动跳过。

Python 调用：

```python
from pipeline import FactorPipeline, PipelineConfig

pipe = FactorPipeline.from_dir("data/sample", PipelineConfig(delay=1, horizon_days=None))
result = pipe.run()
result.print_summary()
```

也可以直接传入已经读好的表：

```python
pipe = FactorPipeline(
    {
        "calendar": calendar,
        "close": close,
        "returns": returns,
        "alpha": alpha,
        "market_cap": market_cap,
        "industry": industry,
        "industry_weights": industry_weights,
        "existing_factors": {"value": value, "size": size},
    },
    {"delay": 1, "horizon_days": 10},
)
result = pipe.run()
```

`horizon_days=None` 时，先在校准窗口计算 RankIC 半衰期，再把半衰期四舍五入为持仓天数。期限扫描只作对照，不决定持仓期。

相关开关在 `PipelineConfig`：`risk_model` 默认 `cne5`，`incremental_baseline` 默认 `auto`，`attribution_model` 默认 `cne5`。CNE5 风格按当前数据能算多少用多少，缺分析师预期、五年增长或完整杠杆时，对应风格直接跳过。

## 输出

默认写到 `output/pipeline/`：

| 路径 | 内容 |
| --- | --- |
| `alpha_constructed.parquet` | 标准化后的因子 |
| `decay/` | RankIC 衰减、半衰期 |
| `tenor_scan.csv` | 各候选持仓期的 RankIC / RankICIR |
| `single_factor/` | 单因子检验原有表格和图 |
| `incremental/` | 与已有因子的 RankIC、回归残差、残差持有期 RankIC |
| `portfolio/` | 调仓记录、净值、相对基准净值曲线、组合/基准/几何超额收益演化图、绩效指标、权重、成交 |
| `attribution/` | 持仓期收益归因 |
| `pipeline_summary.json` | 本次 delay、持仓期、两段窗口和主要结果 |

## 目录

```text
pipeline/                 全流程封装：FactorPipeline、数据装载、结果对象
run_pipeline.py           命令行入口
zscore标准化/             单因子构造
衰减/                     衰减与半衰期
单因子检验/
相关性与增量信息检验/
组合优化/                 风险模型和约束优化
回测/                     含涨跌停、停牌和交易成本的持有期引擎
收益归因/
```
