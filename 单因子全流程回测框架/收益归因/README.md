收益归因说明
============

本目录提供多因子收益归因程序。约定为：

    T 日超额收益  相对  T-1 日持仓权重与 T-1 日风格因子暴露

也就是用前一日收盘后的组合/基准持仓、以及前一日的个股风格暴露，解释下一交易日的超额收益。
最终输出整个持仓期的收益归因结果。


一、文件
--------

收益归因.py     尾盘调仓归因主程序
收益归因_vwap.py  VWAP 调仓归因。每个交易日拆成上午和下午两段后，仍按日输出。
README.md       本说明
data\           输入数据目录（运行 --demo 后会自动生成示例）
output\         输出结果目录


二、环境
--------

Python 3.9+
依赖：pandas、numpy

如尚未安装：

    pip install pandas numpy


三、输入
--------

把下列 CSV 放到同一个数据目录（默认 data\）。
编码支持 utf-8 / utf-8-sig / gbk。
日期字段可用 date 或 日期，代码字段可用 code 或 代码。

1) portfolio_weight.csv     组合每日持仓权重（必须含现金）
   字段：
     date, code, weight
   或：
     date, code, market_value
   说明：
     - 现金代码请写成 CASH 或 现金
     - 若只给市值，程序会用 portfolio_nav.csv 的总资产换算权重
     - 同一日权重之和若偏离 1，程序会归一化

2) portfolio_nav.csv        组合每日总资产和收益
   字段：
     date, total_asset, return
   说明：
     - return 为当日收益率，例如 0.012 表示 1.2%
     - total_asset 为当日总资产

3) benchmark_weight.csv     基准每日持仓权重
   字段：
     date, code, weight
   或：
     date, code, market_value
   说明：
     - 基准若含现金，同样用 CASH / 现金
     - 若基准全仓股票，可不写现金行

4) benchmark_nav.csv        基准每日收益
   字段：
     date, return

5) factor_exposure.csv      每日每只股票的风格因子暴露
   字段：
     date, code, size, beta, momentum, ...
   说明：
     - 除 date、code 外，其余数值列默认都当作风格因子
     - 可选列 market_cap（或 总市值）：用于截面回归加权
     - 现金不需要暴露，程序按 0 处理
     - 暴露使用 T-1 日数据

6) stock_return.csv         每日个股收益（强烈建议提供）
   字段：
     date, code, return
   说明：
     - 用于估计 T 日因子收益，并计算特质收益
     - 没有该文件时，必须提供 factor_return.csv

7) factor_return.csv        每日因子收益（可选）
   字段：
     date, market, size, beta, ...
   说明：
     - 若提供该文件，优先使用其中的因子收益
     - 若不提供，程序用 T-1 暴露对 T 日个股收益做截面回归，估计因子收益
     - 回归默认带截距 market；权重优先 sqrt(market_cap)，否则等权


最小必要输入：
  portfolio_weight.csv
  portfolio_nav.csv
  benchmark_weight.csv
  benchmark_nav.csv
  factor_exposure.csv
  以及 stock_return.csv 与 factor_return.csv 至少一个


四、计算逻辑
------------

对每一个可归因交易日 T：

1. 取 T-1 日组合权重、基准权重、个股风格暴露。
2. 计算 T-1 日组合/基准风格暴露：
     组合暴露_k = sum( 股票权重_i * 暴露_i,k )
     现金权重不贡献风格暴露。
3. 得到 T 日因子收益：
     - 若有 factor_return.csv，直接读取 T 日因子收益
     - 否则做截面回归：
         r_i,T = market_T + sum_k 暴露_i,k,T-1 * 因子收益_k,T + 特质_i,T
4. 分解 T 日超额收益：
     超额_T = 组合收益_T - 基准收益_T
     因子k贡献_T = (组合暴露_k,T-1 - 基准暴露_k,T-1) * 因子收益_k,T
     市场贡献_T   = (组合暴露覆盖权重 - 基准暴露覆盖权重) * market_T
     特质贡献_T   = 组合特质收益_T - 基准特质收益_T
     现金贡献_T   = (组合现金权重_T-1 - 基准现金权重_T-1) * 现金日收益
     未解释残差_T = 超额_T - 上述各项之和
5. 多期汇总：
     组合/基准累计收益按日收益复利，分别得到期末净值。
     累计超额收益(几何) = 组合期末净值 / 基准期末净值 - 1
     各因子、特质、现金、残差的持仓期贡献，用 Carino 方法把每日贡献链接到
     组合累计收益 - 基准累计收益 上，因此各项贡献之和等于该链接目标。

首日只有持仓和暴露、没有更早一日数据，因此首日不参与归因。
归因区间从第二个有完整 T-1 数据的交易日开始。


五、输出
--------

运行后在输出目录生成 4 个文件。主结果是前两个。

1) period_attribution.csv
   总持仓期收益归因摘要，包括：
     持仓起始日、归因起止日、交易日数
     组合累计收益、基准累计收益、累计超额收益
     各因子贡献、特质贡献、现金贡献、未解释残差

2) period_factor_attribution.csv
   总持仓期分项明细，包括：
     平均组合暴露、平均基准暴露、平均主动暴露（均为 T-1）
     因子收益加总、因子累计收益
     算术贡献、链接后贡献
   链接后贡献之和等于组合累计收益减基准累计收益。

3) daily_attribution.csv
   每日组合收益、基准收益、超额收益、特质、现金、残差。

4) daily_factor_attribution.csv
   每日各因子的 T-1 暴露、T 日因子收益、当日贡献。


六、运行方法
------------

1. 用自己的数据

   将 CSV 放入 data\ 后执行：

     python 收益归因.py --data_dir data --output_dir output

2. 先看示例

     python 收益归因.py --demo --data_dir data --output_dir output

   该命令会生成示例数据并完成归因。

3. 只生成示例数据

     python 收益归因.py --make_sample --data_dir data

4. 常用参数

     --cash_return 0.0     现金日收益率，默认 0
     --min_obs 20          截面回归最少股票数
     --no_intercept        截面回归不加市场截距


七、结果阅读
------------

以 period_factor_attribution.csv 为主：

  contrib_linked > 0    该项在持仓期内贡献了正超额
  contrib_linked < 0    该项拖累了超额

  市场/截距     主动权益仓位（含现金差异）带来的市场收益贡献
  各风格因子    主动风格暴露乘以因子收益
  特质收益      选股收益，即无法被风格因子解释的部分
  现金          现金仓位差异乘以现金收益；现金收益为 0 时该项为 0
  未解释残差    申报组合/基准收益与持仓还原收益之间的差异，
                常见原因是交易时点、费用、权重未对齐、个股收益缺失

若未解释残差很大，请先核对：
  1. 权重是否为 T-1 收盘持仓
  2. 收益是否为 T 日收益
  3. 现金是否计入权重
  4. 个股收益是否覆盖主要持仓


八、示例输入片段
----------------

portfolio_nav.csv
  date,total_asset,return
  2024-01-02,100000000,0.0000
  2024-01-03,100850000,0.0085

portfolio_weight.csv
  date,code,weight
  2024-01-02,000001.SZ,0.08
  2024-01-02,000002.SZ,0.07
  2024-01-02,CASH,0.05

benchmark_nav.csv
  date,return
  2024-01-02,0.0000
  2024-01-03,0.0060

factor_exposure.csv
  date,code,size,beta,momentum,volatility,value,liquidity
  2024-01-02,000001.SZ,0.52,-0.18,1.10,-0.33,0.21,0.07

stock_return.csv
  date,code,return
  2024-01-03,000001.SZ,0.015
