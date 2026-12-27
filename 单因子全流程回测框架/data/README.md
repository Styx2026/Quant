# 数据目录

把行情和原始因子放到一个目录里，再用 `python run_pipeline.py --data-dir 该目录` 运行。

宽表第一列是日期，其余列是股票代码。行业文件用 `code,industry`、`date,code,industry` 或日期宽表；行业权重用 `industry,weight` 或日期宽表。

`sample/` 是合成示例，不是真实行情，也不随仓库预存。运行 `python examples/write_sample_data.py`，或直接 `python run_pipeline.py --data-dir data/sample`，都会按 `pipeline/sample_data.py` 生成这套文件。`alpha.csv` 是示例原始因子。正式研究时换成自己的数据目录。

VWAP 调仓还需要 `preclose`、`vwap`、`volume` 和 `limit_status_allday`。

基准收益优先读取 `benchmark_returns.csv`。没有这份文件时，用成分股权重和 `close/preclose - 1` 现算。`benchmark_index.csv` 只作对照，不进入绩效。

可选目录：

- `fields/`：CNE5 基本面描述子，例如 `btop`、`etop`、`cetop`、`dtoa`
- `cne5/`：按组合优化同一套规则预计算的 CNE5 风格暴露
- `risk_cache/`：按交易日缓存的因子收益和特质收益。第 t 日因子收益由第 t-1 日收盘暴露按组合优化同一套截面回归得到。信号日风险由这份缓存按 USE4 估计。收益归因直接读取这份缓存。已经有 `cne5/` 风格暴露时，缓存指纹不再计入 `volume` 和 `shares_outstanding`。
