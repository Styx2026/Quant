# -*- coding: utf-8 -*-
"""CNE5 风格描述子和风格暴露。

按 MSCI《CNE5 Descriptor Details》（2013 年 9 月）构造 A 股模型的 10 个风格。
行情类描述子由收益、无风险利率、市值和成交计算；财务类描述子由调用方传入。
描述子在这里去极值、标准化、合成。残差波动率对 Beta 正交，非线性市值由标准化后的
Size 生成。波动估计只接收已经完成的 10 列风格暴露。本文件不读取数据文件。
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# 参数
# 改描述子窗口只改这一段。构造函数在每次调用时读取这里的当前值。
# 天数都是交易日。权重来自 CNE5 Descriptor Details，已经加总为 1。
# =============================================================================

# 第 t 行暴露对应 t 日收盘。行情描述子的窗口包含第 t 日的收益和成交。
# 因子收益回归不用这一行，而是用第 t-1 行暴露解释第 t 日收益。
# 相对强度按手册再滞后 21 天，窗口截至 t-21 日。
DESCRIPTOR_LAG = 0

# BETA、HSIGMA：超额收益对估计宇宙市值加权超额收益的时序回归。手册式 (1)、(5)。
BETA_WINDOW = 252
BETA_HALFLIFE = 63
# 窗口内允许停牌。有效天数少于此值时，该股票当日的 BETA 和 HSIGMA 记为缺失。
BETA_MIN_OBS = 126

# RSTR：滞后之后的超额对数收益指数加权和。手册式 (2)。
RSTR_WINDOW = 504
RSTR_LAG = 21
RSTR_HALFLIFE = 126
RSTR_MIN_OBS = 252

# DASTD：日超额收益的指数加权波动。手册没有写是否减均值，这里减加权均值。
DASTD_WINDOW = 252
DASTD_HALFLIFE = 42
DASTD_MIN_OBS = 126

# CMRA：过去 12 个月累计超额对数收益的极差。手册式 (3)、(4)。
# 每个“月”固定为 21 个交易日。上市天数要覆盖到该月第一天，才算回看满这个窗口；
# 窗口内部缺失的交易日跳过。整月都没有收益，或 12 个月里有一个月回看不满时，CMRA 缺失，
# 残差波动率改由 DASTD 和 HSIGMA 重新归一。
CMRA_MONTH_DAYS = 21
CMRA_MONTHS = 12

# 换手率。手册式 (9)、(10)、(11)。一个月同样是 21 个交易日。
STOM_DAYS = 21
STOQ_MONTHS = 3
STOA_MONTHS = 12

# 五年增长：斜率除以五年平均值。平均值绝对值低于这个数时增长率没有定义。
GROWTH_YEARS = 5
GROWTH_MEAN_FLOOR = 1e-8

# 单个描述子在期末、估计宇宙内至少要有这么多只有效股票，否则拒绝继续。
MIN_DESCRIPTOR_NAMES = 5

# 描述子去极值。先按稳健尺度剔除疑似数据错误，再把剩余观测截断到均值附近。
# 第一档倍数没有公开，10 倍是可调阈值；第二档 3 倍是截面截断的常用口径。
WINSOR_EXTREME_STD = 10.0
WINSOR_TRIM_STD = 3.0
# 某个风格的描述子全部缺失时，用行业和对数市值回归填补所需要的最少股票数。
IMPUTE_MIN_NAMES = 30
# 行业暴露按行求和后，与 1 的允许偏差。
INDUSTRY_SUM_TOL = 1e-6

# True 时打印描述子计算进度。
VERBOSE = False


# 风格顺序同时是因子暴露里风格列的顺序。非线性市值由波动估计在标准化之后追加。
# 描述子顺序和权重与手册的 Definition 行一致。
CNE5_STYLE_SPECS = (
    ("beta", ("beta",), (1.00,)),
    ("momentum", ("rstr",), (1.00,)),
    ("size", ("lncap",), (1.00,)),
    ("earnings_yield", ("epibs", "etop", "cetop"), (0.68, 0.11, 0.21)),
    ("residual_volatility", ("dastd", "cmra", "hsigma"), (0.74, 0.16, 0.10)),
    ("growth", ("sgro", "egro", "egibs", "egibs_s"), (0.47, 0.24, 0.18, 0.11)),
    ("book_to_price", ("btop",), (1.00,)),
    ("leverage", ("mlev", "dtoa", "blev"), (0.38, 0.35, 0.27)),
    ("liquidity", ("stom", "stoq", "stoa"), (0.35, 0.35, 0.30)),
)
CNE5_GENERATED_STYLE = "non_linear_size"
CNE5_STYLE_NAMES = tuple(name for name, _, _ in CNE5_STYLE_SPECS) + (CNE5_GENERATED_STYLE,)
CNE5_INPUT_STYLE_COUNT = len(CNE5_STYLE_SPECS)
CNE5_DESCRIPTOR_WEIGHTS = tuple(weights for _, _, weights in CNE5_STYLE_SPECS)
CNE5_BETA_INDEX = 0
CNE5_SIZE_INDEX = 2
CNE5_RESVOL_INDEX = 4

# 这三项由行情直接计算，其余 11 个描述子来自财务报表或分析师预期。
MARKET_DESCRIPTOR_NAMES = ("beta", "rstr", "lncap", "dastd", "cmra", "hsigma", "stom", "stoq", "stoa")
FUNDAMENTAL_DESCRIPTOR_NAMES = (
    "epibs", "etop", "cetop",
    "sgro", "egro", "egibs", "egibs_s",
    "btop",
    "mlev", "dtoa", "blev",
)

DESCRIPTOR_LABELS = {
    "beta": "BETA 贝塔",
    "rstr": "RSTR 相对强度",
    "lncap": "LNCAP 对数总市值",
    "epibs": "EPIBS 分析师预测盈利价格比",
    "etop": "ETOP 过去十二个月盈利市值比",
    "cetop": "CETOP 现金盈利价格比",
    "dastd": "DASTD 日超额收益波动",
    "cmra": "CMRA 累计收益极差",
    "hsigma": "HSIGMA 贝塔回归残差波动",
    "sgro": "SGRO 五年销售收入增长",
    "egro": "EGRO 五年盈利增长",
    "egibs": "EGIBS 分析师长期盈利增长",
    "egibs_s": "EGIBS_s 分析师短期盈利增长",
    "btop": "BTOP 账面市值比",
    "mlev": "MLEV 市场杠杆",
    "dtoa": "DTOA 总负债比总资产",
    "blev": "BLEV 账面杠杆",
    "stom": "STOM 一个月换手",
    "stoq": "STOQ 三个月换手",
    "stoa": "STOA 十二个月换手",
    "non_linear_size": "NLSIZE 非线性市值",
}


def _log(message: str) -> None:
    if VERBOSE:
        print(message)


def _validate_descriptor_parameters() -> None:
    """检查窗口参数。半衰期、滞后天数和权重都在调用时读取，方便外部临时改口径。"""
    positive_ints = {
        "BETA_WINDOW": BETA_WINDOW,
        "BETA_HALFLIFE": BETA_HALFLIFE,
        "BETA_MIN_OBS": BETA_MIN_OBS,
        "RSTR_WINDOW": RSTR_WINDOW,
        "RSTR_LAG": RSTR_LAG,
        "RSTR_HALFLIFE": RSTR_HALFLIFE,
        "RSTR_MIN_OBS": RSTR_MIN_OBS,
        "DASTD_WINDOW": DASTD_WINDOW,
        "DASTD_HALFLIFE": DASTD_HALFLIFE,
        "DASTD_MIN_OBS": DASTD_MIN_OBS,
        "CMRA_MONTH_DAYS": CMRA_MONTH_DAYS,
        "CMRA_MONTHS": CMRA_MONTHS,
        "STOM_DAYS": STOM_DAYS,
        "STOQ_MONTHS": STOQ_MONTHS,
        "STOA_MONTHS": STOA_MONTHS,
        "GROWTH_YEARS": GROWTH_YEARS,
        "MIN_DESCRIPTOR_NAMES": MIN_DESCRIPTOR_NAMES,
    }
    for name, value in positive_ints.items():
        if int(value) != value or value <= 0:
            raise ValueError(f"{name} 必须是正整数。")
    if DESCRIPTOR_LAG < 0:
        raise ValueError("DESCRIPTOR_LAG 不能为负。")
    if BETA_MIN_OBS > BETA_WINDOW or DASTD_MIN_OBS > DASTD_WINDOW or RSTR_MIN_OBS > RSTR_WINDOW:
        raise ValueError("描述子的最少有效天数不能超过其窗口长度。")
    if STOQ_MONTHS > STOA_MONTHS:
        raise ValueError("STOQ_MONTHS 不能大于 STOA_MONTHS。")
    if GROWTH_MEAN_FLOOR < 0:
        raise ValueError("GROWTH_MEAN_FLOOR 不能为负。")
    if WINSOR_TRIM_STD <= 0 or WINSOR_EXTREME_STD <= WINSOR_TRIM_STD:
        raise ValueError("需要满足 0 < WINSOR_TRIM_STD < WINSOR_EXTREME_STD。")
    if IMPUTE_MIN_NAMES < 5:
        raise ValueError("IMPUTE_MIN_NAMES 至少为 5。")
    if INDUSTRY_SUM_TOL <= 0:
        raise ValueError("INDUSTRY_SUM_TOL 必须为正。")
    if CNE5_STYLE_SPECS[CNE5_BETA_INDEX][0] != "beta":
        raise ValueError("CNE5 风格顺序被改动后，Beta 已不在约定列。")
    if CNE5_STYLE_SPECS[CNE5_SIZE_INDEX][0] != "size":
        raise ValueError("CNE5 风格顺序被改动后，Size 已不在约定列。")
    if CNE5_STYLE_SPECS[CNE5_RESVOL_INDEX][0] != "residual_volatility":
        raise ValueError("CNE5 风格顺序被改动后，残差波动率已不在约定列。")
    for name, descriptors, weights in CNE5_STYLE_SPECS:
        if len(descriptors) != len(weights):
            raise ValueError(f"{name} 的描述子数量和权重数量不一致。")
        if abs(float(np.sum(weights)) - 1.0) > 1e-8:
            raise ValueError(f"{name} 的描述子权重之和必须为 1。")


def _required_history() -> tuple[int, str]:
    """期末要形成全部行情描述子时，样本至少要有多少个交易日。"""
    candidates = {
        "BETA": DESCRIPTOR_LAG + BETA_WINDOW,
        "DASTD": DESCRIPTOR_LAG + DASTD_WINDOW,
        "RSTR": RSTR_LAG + RSTR_WINDOW,
        "CMRA": DESCRIPTOR_LAG + CMRA_MONTH_DAYS * CMRA_MONTHS,
        "流动性": DESCRIPTOR_LAG + STOM_DAYS * STOA_MONTHS,
    }
    name = max(candidates, key=candidates.get)
    return candidates[name], name


def _exp_weights(length: int, halflife: float) -> np.ndarray:
    """窗口内的指数权重。最后一天年龄为 0、权重为 1，不在这里归一。"""
    age = np.arange(length - 1, -1, -1, dtype=float)
    return np.exp(-np.log(2.0) * age / halflife)


def _as_float(array, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.size == 0:
        raise ValueError(f"{name} 是空的。")
    return values


def _panel(values, n_dates: int, n_names: int, name: str) -> np.ndarray:
    """把 (N,) 或 (T, N) 收成 (T, N)。一维输入按样本期内不变处理。"""
    array = _as_float(values, name)
    if array.ndim == 1:
        if array.shape != (n_names,):
            raise ValueError(f"{name} 的长度必须等于股票数。")
        return np.broadcast_to(array, (n_dates, n_names)).copy()
    if array.ndim == 2 and array.shape == (n_dates, n_names):
        return array.copy()
    raise ValueError(f"{name} 的形状必须是 (N,) 或 (T, N)。")


def _risk_free_series(risk_free, n_dates: int) -> np.ndarray:
    """无风险收益收成 (T,)。允许传入一个常数。"""
    array = _as_float(risk_free, "无风险收益")
    if array.ndim == 0:
        return np.full(n_dates, float(array))
    array = array.reshape(-1)
    if array.shape != (n_dates,):
        raise ValueError("无风险收益必须是标量或长度等于交易日数的一维数组。")
    return array.copy()


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """分母为 0、缺失或无穷时结果为缺失，不用 0 填充。"""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    out = np.full(numerator.shape, np.nan, dtype=float)
    ok = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 0)
    out[ok] = numerator[ok] / denominator[ok]
    return out


def _finite_on_last(values: np.ndarray, universe: np.ndarray) -> int:
    sample = values if values.ndim == 1 else values[-1]
    return int(np.sum(universe & np.isfinite(sample)))


def leverage_descriptors(
    market_equity,
    preferred_equity,
    long_term_debt,
    book_equity,
    total_debt,
    total_assets,
) -> dict[str, np.ndarray]:
    """按手册式 (6)、(7)、(8) 计算三个杠杆描述子。

    MLEV = (普通股市值 + 优先股账面 + 长期债务账面) / 普通股市值
    DTOA = 总债务账面 / 总资产账面
    BLEV = (普通股账面 + 优先股账面 + 长期债务账面) / 普通股账面

    六个输入的形状要能互相广播，通常都是 (N,) 或 (T, N)。
    优先股没有单独披露时，调用方应传入 0；不传数组不会被当成 0。
    """
    me = _as_float(market_equity, "普通股市值")
    pe = _as_float(preferred_equity, "优先股账面")
    ld = _as_float(long_term_debt, "长期债务账面")
    be = _as_float(book_equity, "普通股账面")
    td = _as_float(total_debt, "总债务账面")
    ta = _as_float(total_assets, "总资产账面")
    return {
        "mlev": _divide(me + pe + ld, me),
        "dtoa": _divide(td, ta),
        "blev": _divide(be + pe + ld, be),
    }


def trailing_fundamental_growth(annual_per_share) -> np.ndarray:
    """五年每股序列对时间做等权回归，再用斜率除以五年平均值。

    手册对 SGRO、EGRO 的定义相同：时间斜率 / 期间平均每股销售收入或每股盈利。
    年份按从旧到新放在长度为 GROWTH_YEARS 的那一维。

    形状
    ----
    (5, N)
        一套五年序列，返回 (N,)。
    (T, 5, N)
        每个交易日一套五年序列，返回 (T, N)。

    五年里有任何一年缺失，该股票的增长率为缺失。平均值为负时仍按手册相除，
    极端值留给后面的去极值；平均值接近 0 时记为缺失。
    """
    years = _as_float(annual_per_share, "年度每股序列")
    width = GROWTH_YEARS
    if years.ndim == 2 and years.shape[0] == width:
        return _growth_along_years(years)
    if years.ndim == 3 and years.shape[1] == width:
        out = np.full((years.shape[0], years.shape[2]), np.nan)
        for date in range(years.shape[0]):
            out[date] = _growth_along_years(years[date])
        return out
    raise ValueError(
        f"年度每股序列的形状必须是 ({width}, N) 或 (T, {width}, N)，"
        "并且年份沿长度为 "
        f"{width} 的那一维、从旧到新排列。"
    )


def _growth_along_years(years: np.ndarray) -> np.ndarray:
    """years 的形状是 (年数, 股票数)，年序从旧到新。"""
    n_years, n_names = years.shape
    time = np.arange(n_years, dtype=float)
    time_center = time - time.mean()
    time_variance = float(np.mean(time_center ** 2))
    valid = np.all(np.isfinite(years), axis=0)
    out = np.full(n_names, np.nan)
    if not valid.any():
        return out
    observed = years[:, valid]
    average = observed.mean(axis=0)
    slope = (time_center[:, None] * (observed - average)).mean(axis=0) / time_variance
    usable = np.abs(average) >= GROWTH_MEAN_FLOOR
    result = np.full(observed.shape[1], np.nan)
    result[usable] = slope[usable] / average[usable]
    out[valid] = result
    return out


def _universe_excess_return(excess: np.ndarray, cap: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """估计宇宙的市值加权超额收益。第 t 日用第 t-1 日收盘市值加权。
    当天没有收益、或前一日没有正市值的股票不进入权重。样本第一天没有前一日市值，市场收益留空。"""
    out = np.full(excess.shape[0], np.nan)
    for date in range(1, excess.shape[0]):
        # 第 date 日的市场收益用前一日收盘市值加权，权重在当日收益发生前已经知道。
        prior_cap = cap[date - 1]
        mask = universe & np.isfinite(excess[date]) & np.isfinite(prior_cap) & (prior_cap > 0)
        if not mask.any():
            continue
        weights = prior_cap[mask]
        weights = weights / weights.sum()
        out[date] = float(weights @ excess[date, mask])
    return out


def _history_slice(date: int, length: int, lag: int) -> tuple[int, int] | None:
    """暴露日 date 向前取 length 天，并且不包含最近 lag 天。窗口超出样本开头时返回 None。"""
    end = date - lag + 1
    start = end - length
    if start < 0 or end <= start:
        return None
    return start, end


def _rolling_beta_hsigma(
    excess: np.ndarray,
    market: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """逐日估计 BETA 和 HSIGMA。

    手册式 (1)：r - rf = alpha + beta * R + e。R 是估计宇宙的市值加权超额收益。
    回归权重的半衰期是 BETA_HALFLIFE，窗口是 BETA_WINDOW。HSIGMA 是同一组
    指数权重下残差的标准差，对应手册式 (5)。权重在窗口内归一，分母用权重和。
    """
    n_dates, n_names = excess.shape
    beta = np.full((n_dates, n_names), np.nan)
    hsigma = np.full((n_dates, n_names), np.nan)
    weights = _exp_weights(BETA_WINDOW, BETA_HALFLIFE)
    for date in range(n_dates):
        bounds = _history_slice(date, BETA_WINDOW, DESCRIPTOR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        response = excess[start:end]
        factor = market[start:end]
        valid_factor = np.isfinite(factor)
        mask = np.isfinite(response) & valid_factor[:, None]
        weighted = np.where(mask, weights[:, None], 0.0)
        count = mask.sum(axis=0)
        weight_sum = weighted.sum(axis=0)
        enough = (count >= BETA_MIN_OBS) & (weight_sum > 0)
        if not enough.any():
            continue
        filled_response = np.where(mask, response, 0.0)
        filled_factor = np.where(valid_factor[:, None], factor[:, None], 0.0)
        mean_factor = (weighted * filled_factor).sum(axis=0) / np.maximum(weight_sum, 1e-18)
        mean_response = (weighted * filled_response).sum(axis=0) / np.maximum(weight_sum, 1e-18)
        factor_center = np.where(mask, filled_factor - mean_factor, 0.0)
        response_center = np.where(mask, filled_response - mean_response, 0.0)
        factor_variance = (weighted * factor_center * factor_center).sum(axis=0)
        covariance = (weighted * factor_center * response_center).sum(axis=0)
        good = enough & (factor_variance > 1e-18)
        slope = np.zeros(n_names)
        slope[good] = covariance[good] / factor_variance[good]
        residual = np.where(mask, filled_response - mean_response - slope * (filled_factor - mean_factor), 0.0)
        residual_variance = (weighted * residual * residual).sum(axis=0) / np.maximum(weight_sum, 1e-18)
        beta[date, good] = slope[good]
        hsigma[date, good] = np.sqrt(np.maximum(residual_variance[good], 0.0))
    return beta, hsigma


def _rolling_ew_volatility(excess: np.ndarray) -> np.ndarray:
    """DASTD：窗口内日超额收益围绕指数加权均值的波动。"""
    n_dates, n_names = excess.shape
    out = np.full((n_dates, n_names), np.nan)
    weights = _exp_weights(DASTD_WINDOW, DASTD_HALFLIFE)
    for date in range(n_dates):
        bounds = _history_slice(date, DASTD_WINDOW, DESCRIPTOR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        response = excess[start:end]
        mask = np.isfinite(response)
        weighted = np.where(mask, weights[:, None], 0.0)
        count = mask.sum(axis=0)
        weight_sum = weighted.sum(axis=0)
        good = (count >= DASTD_MIN_OBS) & (weight_sum > 0)
        if not good.any():
            continue
        filled = np.where(mask, response, 0.0)
        center = (weighted * filled).sum(axis=0) / np.maximum(weight_sum, 1e-18)
        deviation = np.where(mask, filled - center, 0.0)
        variance = (weighted * deviation * deviation).sum(axis=0) / np.maximum(weight_sum, 1e-18)
        out[date, good] = np.sqrt(np.maximum(variance[good], 0.0))
    return out


def _rolling_relative_strength(log_excess: np.ndarray) -> np.ndarray:
    """RSTR：跳过最近 RSTR_LAG 天后，对 T 个交易日的超额对数收益做指数加权和。

    手册写的是求和，不是平均，因此这里的指数权重不归一。标准化会去掉公因子，
    保留下来的是窗口内部的相对权重。权重半衰期为 RSTR_HALFLIFE，
    窗口里最新的那一天权重最大。
    """
    n_dates, n_names = log_excess.shape
    out = np.full((n_dates, n_names), np.nan)
    weights = _exp_weights(RSTR_WINDOW, RSTR_HALFLIFE)
    for date in range(n_dates):
        bounds = _history_slice(date, RSTR_WINDOW, RSTR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        response = log_excess[start:end]
        mask = np.isfinite(response)
        weighted = np.where(mask, weights[:, None], 0.0)
        good = mask.sum(axis=0) >= RSTR_MIN_OBS
        if not good.any():
            continue
        filled = np.where(mask, response, 0.0)
        total = (weighted * filled).sum(axis=0)
        out[date, good] = total[good]
    return out


def _parse_listing_days(listing_days, n_dates: int, n_names: int) -> np.ndarray:
    """上市天数收成 (T, N)。数值是从上市日到该行的交易日数，上市当天为 1。"""
    values = _as_float(listing_days, "上市天数")
    if values.shape != (n_dates, n_names):
        raise ValueError("上市天数的形状必须是 (T, N)。上市当天为 1，未上市用 0 或 NaN。")
    if np.any(np.isfinite(values) & (values < 0)):
        raise ValueError("上市天数不能为负。未上市用 0 或 NaN。")
    return values


def _month_covered(listing_on_date: np.ndarray, date: int, window_start: int, n_months: int, month_days: int) -> np.ndarray:
    """上市天数含当天。从该月第一天到当天的天数不超过上市天数，这个月才算回看满。"""
    month_start = window_start + np.arange(n_months) * month_days
    needed = date - month_start + 1
    age = listing_on_date.reshape(1, -1)
    return np.isfinite(age) & (age >= needed.reshape(-1, 1))


def _monthly_log_excess(log_excess: np.ndarray, listing_days: np.ndarray) -> np.ndarray:
    """把日超额对数收益收成不重叠的月度超额对数收益，月份从旧到新。

    返回形状 (T, 月数, N)。样本还凑不齐窗口时，整行是 NaN。
    上市天数要覆盖该月的 21 个交易日，这个月才计算；窗口内部缺失的交易日不计入合计。
    整月都没有有效收益时，该月为 NaN。月度超额对数收益等于有效日
    ln(1+r) - ln(1+rf) 的和，也就是手册里的月度复利超额对数收益。
    """
    n_dates, n_names = log_excess.shape
    n_months = CMRA_MONTHS
    month_days = CMRA_MONTH_DAYS
    out = np.full((n_dates, n_months, n_names), np.nan)
    length = n_months * month_days
    for date in range(n_dates):
        bounds = _history_slice(date, length, DESCRIPTOR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        block = log_excess[start:end].reshape(n_months, month_days, n_names)
        covered = _month_covered(listing_days[date], date, start, n_months, month_days)
        observed = covered & np.isfinite(block).any(axis=1)
        month_sum = np.where(observed, np.nansum(block, axis=1), np.nan)
        out[date] = month_sum
    return out


def _cumulative_range(monthly_oldest_first: np.ndarray) -> np.ndarray:
    """由从旧到新的月度超额对数收益计算 CMRA。

    Z(1) 是最近一个月，Z(2) 是最近两个月之和，直到 Z(12)。
    CMRA = max Z - min Z。任何一个月缺失，CMRA 就缺失。
    """
    newest_first = monthly_oldest_first[:, ::-1, :]
    valid = np.isfinite(newest_first).all(axis=1)
    # 缺失月份先当成 0 只是为了让累加可以做，算完立刻改回缺失。
    cumulative = np.cumsum(np.where(np.isfinite(newest_first), newest_first, 0.0), axis=1)
    span = cumulative.max(axis=1) - cumulative.min(axis=1)
    span = span.astype(float)
    span[~valid] = np.nan
    return span


def _rolling_liquidity(turnover: np.ndarray, listing_days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STOM、STOQ、STOA。

    日换手 = 成交量 / 流通股本或总股本，由调用方保证分子分母是同一口径。
    STOM 是过去一个月日换手之和的对数。STOQ、STOA 先把每个月的换手和还原出来，
    再取 3 个月或 12 个月的算术平均，最后取对数。这和手册先写 exp(STOM) 再平均是同一件事。
    每个月都要能回看满 21 个交易日：上市天数没有覆盖到该月第一天时，这个月不计算。
    窗口内部缺失的成交日跳过，只用有效日的换手相加，不用 0 代替缺失成交。
    整月没有有效换手，或有效换手之和不是正数时，该月记为缺失。
    停牌日如果调用方把成交量写成 0，会按真实的零换手进入合计。
    """
    n_dates, n_names = turnover.shape
    n_months = STOA_MONTHS
    month_days = STOM_DAYS
    stom = np.full((n_dates, n_names), np.nan)
    stoq = np.full((n_dates, n_names), np.nan)
    stoa = np.full((n_dates, n_names), np.nan)
    length = n_months * month_days
    for date in range(n_dates):
        bounds = _history_slice(date, length, DESCRIPTOR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        block = turnover[start:end].reshape(n_months, month_days, n_names)
        covered = _month_covered(listing_days[date], date, start, n_months, month_days)
        observed = covered & np.isfinite(block).any(axis=1)
        month_sum = np.where(observed, np.nansum(block, axis=1), np.nan)
        positive = np.isfinite(month_sum) & (month_sum > 0)
        month_sum = np.where(positive, month_sum, np.nan)
        newest_first = month_sum[::-1]
        recent = newest_first[0]
        quarter = newest_first[:STOQ_MONTHS]
        year = newest_first[:STOA_MONTHS]
        stom[date] = np.where(np.isfinite(recent), np.log(recent), np.nan)
        quarter_ok = np.isfinite(quarter).all(axis=0)
        year_ok = np.isfinite(year).all(axis=0)
        stoq[date, quarter_ok] = np.log(quarter[:, quarter_ok].mean(axis=0))
        stoa[date, year_ok] = np.log(year[:, year_ok].mean(axis=0))
    return stom, stoq, stoa


def _log_excess_return(stock_return: np.ndarray, risk_free: np.ndarray) -> np.ndarray:
    """ln(1+r) - ln(1+rf)。收益小于 -1 时对数没有定义，记为缺失。"""
    risk_free_column = risk_free.reshape(-1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_excess = np.log1p(stock_return) - np.log1p(risk_free_column)
    invalid = (
        ~np.isfinite(stock_return)
        | ~np.isfinite(risk_free_column)
        | (stock_return <= -1.0)
        | (risk_free_column <= -1.0)
    )
    log_excess[invalid] = np.nan
    return log_excess


def _simple_excess(stock_return: np.ndarray, risk_free: np.ndarray) -> np.ndarray:
    """简单超额收益 r - rf。波动估计和 BETA 都使用这个口径。"""
    excess = stock_return - risk_free.reshape(-1, 1)
    excess[~np.isfinite(stock_return) | ~np.isfinite(risk_free.reshape(-1, 1))] = np.nan
    return excess


def _stack_descriptors(columns: list[np.ndarray]) -> np.ndarray:
    """同一风格的描述子拼成 (N, D) 或 (T, N, D)。有任一列随时间变化时，静态列被广播到每一天。"""
    if all(column.ndim == 1 for column in columns):
        return np.column_stack(columns)
    n_dates = next(column.shape[0] for column in columns if column.ndim == 2)
    n_names = columns[0].shape[-1]
    stacked = []
    for column in columns:
        if column.ndim == 1:
            stacked.append(np.broadcast_to(column, (n_dates, n_names)))
        else:
            stacked.append(column)
    return np.stack(stacked, axis=-1)


def _require_finite(name: str, values: np.ndarray, universe: np.ndarray) -> None:
    count = _finite_on_last(values, universe)
    if count < MIN_DESCRIPTOR_NAMES:
        label = DESCRIPTOR_LABELS.get(name, name)
        raise ValueError(
            f"{label} 在期末的估计宇宙里只有 {count} 只有效股票，"
            f"至少需要 {MIN_DESCRIPTOR_NAMES} 只。请检查样本长度、停牌和该描述子的输入。"
        )


def _parse_halted(halted, n_dates: int, n_names: int) -> np.ndarray:
    """停牌标记收成 (T, N)。True 表示当天停牌。省略时没有任何停牌。"""
    if halted is None:
        return np.zeros((n_dates, n_names), dtype=bool)
    mask = np.asarray(halted, dtype=bool)
    if mask.shape != (n_dates, n_names):
        raise ValueError("停牌标记的形状必须是 (T, N)，True 表示当天停牌。")
    return mask


def _resume_day(halted: np.ndarray) -> np.ndarray:
    """停牌段落后的第一个交易日。样本第一天即使未停牌，也不当作复牌。"""
    resume = np.zeros(halted.shape, dtype=bool)
    resume[1:] = halted[:-1] & ~halted[1:]
    return resume


def build_cne5_descriptors(
    stock_return,
    risk_free,
    market_cap,
    volume,
    shares_outstanding,
    fundamental_descriptors,
    listing_days,
    estimation_universe=None,
    annual_sales_per_share=None,
    annual_earnings_per_share=None,
    leverage_components=None,
    halted=None,
) -> dict:
    """构造 CNE5 的原始描述子，并按风格包好，供波动估计使用。

    参数
    ----
    stock_return :
        形状 (T, N) 的日简单收益，还没有减无风险利率，也不是对数收益。
    risk_free :
        标量或形状 (T,) 的日无风险收益，和 stock_return 对齐。
    market_cap :
        形状 (N,) 或 (T, N) 的总市值，必须为正。第 t 行是 t 日收盘市值。
        本函数不再把市值往后移一天。因子收益回归使用前一行市值。
    volume, shares_outstanding :
        成交量和股本，形状与市值相同的规则：成交量必须是 (T, N)，股本可以是 (N,) 或 (T, N)。
        换手 = 成交量 / 股本。两者要用同一股本口径。
    fundamental_descriptors :
        字典。键是 epibs、etop、cetop、sgro、egro、egibs、egibs_s、btop、mlev、dtoa、blev。
        值是 (N,) 或 (T, N) 的原始比值或增长率，不要事先标准化。
        sgro、egro 可以由年度每股序列生成；mlev、dtoa、blev 可以由杠杆分量生成。
        已经出现在字典里的描述子不会被这两个生成结果覆盖。
    estimation_universe :
        形状 (N,) 的布尔数组。BETA 的市场收益只使用这个宇宙。省略时全部股票都进入。
    listing_days :
        形状 (T, N)。从上市日到该行的交易日数，上市当天为 1，未上市为 0 或 NaN。
        换手和 CMRA 用它判断 21 个交易日的窗口有没有回看满，不用第一笔有效成交来猜测上市日。
    halted :
        形状 (T, N) 的停牌标记，True 表示当天停牌。停牌日和复牌第一天的收益不进入
        BETA、波动和相对强度，避免把整段累计涨跌当成一天。省略时视为没有停牌。
    annual_sales_per_share, annual_earnings_per_share :
        可选，形状 (5, N) 或 (T, 5, N)，年份从旧到新。用来计算 SGRO、EGRO。
    leverage_components :
        可选字典，键为 market_equity、preferred_equity、long_term_debt、book_equity、
        total_debt、total_assets。market_equity 省略时用 market_cap。

    返回
    ----
    dict
        style_descriptors 是 9 组数组，不含非线性市值。
        style_descriptor_weights 是手册权重。
        descriptors 是 20 个原始描述子，键为描述子名称。
        10 列风格暴露由 build_cne5_style_exposures 在这些描述子上继续算完。
    """
    _validate_descriptor_parameters()
    returns = _as_float(stock_return, "股票收益")
    if returns.ndim != 2:
        raise ValueError("股票收益必须是形状 (T, N) 的简单收益。")
    n_dates, n_names = returns.shape
    required, binding = _required_history()
    if n_dates < required:
        raise ValueError(
            f"样本有 {n_dates} 个交易日，计算 {binding} 需要至少 {required} 个交易日。"
        )
    risk_free_series = _risk_free_series(risk_free, n_dates)
    cap = _panel(market_cap, n_dates, n_names, "市值")
    if np.any(np.isfinite(cap) & (cap <= 0)):
        raise ValueError("市值必须为正。缺失可以用 NaN，不能用 0 或负数。")
    traded = _as_float(volume, "成交量")
    if traded.shape != (n_dates, n_names):
        raise ValueError("成交量的形状必须是 (T, N)。")
    shares = _panel(shares_outstanding, n_dates, n_names, "股本")
    listed_for = _parse_listing_days(listing_days, n_dates, n_names)

    if estimation_universe is None:
        universe = np.ones(n_names, dtype=bool)
    else:
        universe = np.asarray(estimation_universe, dtype=bool)
        if universe.shape != (n_names,):
            raise ValueError("估计宇宙掩码的形状必须是 (N,)。")
    if int(universe.sum()) < MIN_DESCRIPTOR_NAMES:
        raise ValueError("估计宇宙里的股票太少，无法构造描述子。")

    fundamentals = _collect_fundamentals(
        fundamental_descriptors,
        annual_sales_per_share,
        annual_earnings_per_share,
        leverage_components,
        cap,
        n_dates,
        n_names,
    )
    for name, values in fundamentals.items():
        _require_finite(name, values, universe)

    _log(f"开始计算 CNE5 行情描述子，样本 {n_dates} 天、{n_names} 只股票。")
    excess = _simple_excess(returns, risk_free_series)
    log_excess = _log_excess_return(returns, risk_free_series)
    halt_mask = _parse_halted(halted, n_dates, n_names)
    # 复牌日的收益通常是相对停牌前收盘的累计收益，不能当作普通的一天放进描述子窗口。
    blocked = halt_mask | _resume_day(halt_mask)
    not_listed = ~np.isfinite(listed_for) | (listed_for < 1)
    excess[blocked | not_listed] = np.nan
    log_excess[blocked | not_listed] = np.nan
    market = _universe_excess_return(excess, cap, universe)
    beta, hsigma = _rolling_beta_hsigma(excess, market)
    descriptors = {
        "beta": beta,
        "hsigma": hsigma,
        "dastd": _rolling_ew_volatility(excess),
        "rstr": _rolling_relative_strength(log_excess),
        "cmra": _cumulative_range(_monthly_log_excess(log_excess, listed_for)),
        "lncap": np.log(cap),
    }
    turnover = _divide(traded, shares)
    turnover[~(traded >= 0) | ~(shares > 0) | not_listed] = np.nan
    descriptors["stom"], descriptors["stoq"], descriptors["stoa"] = _rolling_liquidity(turnover, listed_for)
    descriptors.update(fundamentals)

    for name in MARKET_DESCRIPTOR_NAMES:
        _require_finite(name, descriptors[name], universe)

    style_descriptors = []
    style_weights = []
    descriptor_names = []
    for _style_name, names, weights in CNE5_STYLE_SPECS:
        columns = [descriptors[name] for name in names]
        style_descriptors.append(_stack_descriptors(columns))
        style_weights.append(np.asarray(weights, dtype=float))
        descriptor_names.append(tuple(names))

    _log("CNE5 描述子计算完成。")
    return {
        "style_descriptors": style_descriptors,
        "style_descriptor_weights": style_weights,
        "style_names": list(CNE5_STYLE_NAMES),
        "descriptor_names": descriptor_names,
        "descriptors": descriptors,
        "notes": [
            "行情描述子在样本开头的窗口还没满，这些日期的风格暴露为空，不进入协方差。",
        ],
    }


def _collect_fundamentals(
    fundamental_descriptors,
    annual_sales_per_share,
    annual_earnings_per_share,
    leverage_components,
    market_cap: np.ndarray,
    n_dates: int,
    n_names: int,
) -> dict[str, np.ndarray]:
    """整理 11 个财务描述子。显式传入的值优先于由年度序列或杠杆分量算出的值。"""
    if fundamental_descriptors is None:
        provided = {}
    else:
        if not isinstance(fundamental_descriptors, dict):
            raise ValueError("fundamental_descriptors 必须是描述子名称到数组的字典。")
        provided = dict(fundamental_descriptors)
    unknown = sorted(set(provided) - set(FUNDAMENTAL_DESCRIPTOR_NAMES))
    if unknown:
        raise ValueError("无法识别的财务描述子：" + "、".join(unknown) + "。")

    generated: dict[str, np.ndarray] = {}
    if annual_sales_per_share is not None:
        generated["sgro"] = trailing_fundamental_growth(annual_sales_per_share)
    if annual_earnings_per_share is not None:
        generated["egro"] = trailing_fundamental_growth(annual_earnings_per_share)
    if leverage_components is not None:
        if not isinstance(leverage_components, dict):
            raise ValueError("leverage_components 必须是字典。")
        required = ("preferred_equity", "long_term_debt", "book_equity", "total_debt", "total_assets")
        missing_parts = [key for key in required if key not in leverage_components]
        if missing_parts:
            raise ValueError("杠杆分量缺少：" + "、".join(missing_parts) + "。")
        market_equity = leverage_components.get("market_equity", market_cap)
        generated.update(
            leverage_descriptors(
                market_equity,
                leverage_components["preferred_equity"],
                leverage_components["long_term_debt"],
                leverage_components["book_equity"],
                leverage_components["total_debt"],
                leverage_components["total_assets"],
            )
        )

    merged = dict(generated)
    merged.update(provided)
    missing = [name for name in FUNDAMENTAL_DESCRIPTOR_NAMES if name not in merged]
    if missing:
        labels = "、".join(DESCRIPTOR_LABELS[name] for name in missing)
        raise ValueError(f"缺少财务描述子：{labels}。")

    checked = {}
    for name in FUNDAMENTAL_DESCRIPTOR_NAMES:
        checked[name] = _coerce_descriptor(merged[name], n_dates, n_names, DESCRIPTOR_LABELS[name])
    return checked


def _coerce_descriptor(values, n_dates: int, n_names: int, label: str) -> np.ndarray:
    """财务描述子接受 (N,) 或 (T, N)。(N,) 保持一维，以便市值不变时风格可以缓存。"""
    array = _as_float(values, label)
    if array.ndim == 1 and array.shape == (n_names,):
        return array.copy()
    if array.ndim == 2 and array.shape == (n_dates, n_names):
        return array.copy()
    raise ValueError(f"{label} 的形状必须是 (N,) 或 (T, N)。")


class _ExposureNotReady(ValueError):
    """当天的风格截面还没有可用的差异。这一天的风格暴露留空。"""


def _clean_descriptor(values: np.ndarray, estimation_universe: np.ndarray) -> np.ndarray:
    """估计宇宙内先用中位数和 MAD 剔除疑似数据错误，再按普通均值和标准差截断。

    阈值来自估计宇宙，截断作用到全部股票，使宇宙外的股票使用同一把尺子。
    """
    cleaned = np.array(values, dtype=float, copy=True).reshape(-1)
    if cleaned.shape[0] != estimation_universe.shape[0]:
        raise ValueError("描述子长度必须等于股票数。")
    cleaned[~np.isfinite(cleaned)] = np.nan
    base = estimation_universe & np.isfinite(cleaned)
    if base.sum() < 5:
        raise _ExposureNotReady("估计宇宙内有效描述子少于 5 只股票，无法标准化。")

    center = np.median(cleaned[base])
    mad = np.median(np.abs(cleaned[base] - center))
    robust_scale = 1.4826 * mad
    if robust_scale > 1e-12:
        too_far = np.isfinite(cleaned) & (np.abs(cleaned - center) > WINSOR_EXTREME_STD * robust_scale)
        cleaned[too_far] = np.nan
        base = estimation_universe & np.isfinite(cleaned)
        if base.sum() < 5:
            raise _ExposureNotReady("剔除极端描述子后，估计宇宙内剩余股票少于 5 只。")

    mean = float(np.mean(cleaned[base]))
    std = float(np.std(cleaned[base], ddof=0))
    if not np.isfinite(std) or std < 1e-12:
        raise _ExposureNotReady("描述子在估计宇宙内没有截面波动，不能作为风格原料。")
    lower = mean - WINSOR_TRIM_STD * std
    upper = mean + WINSOR_TRIM_STD * std
    finite = np.isfinite(cleaned)
    cleaned[finite] = np.clip(cleaned[finite], lower, upper)
    return cleaned


def _standardize(values: np.ndarray, cap: np.ndarray, estimation_universe: np.ndarray) -> np.ndarray:
    """市值加权均值做中心，等权标准差做尺度。

    市值加权均值使市值加权组合的风格暴露接近 0。等权标准差避免超大市值股票单独决定尺度。
    """
    usable = estimation_universe & np.isfinite(values) & np.isfinite(cap) & (cap > 0)
    if usable.sum() < 5:
        raise _ExposureNotReady("标准化时估计宇宙内同时具备描述子和正市值的股票少于 5 只。")
    center = float(np.average(values[usable], weights=cap[usable]))
    scale = float(np.sqrt(np.mean((values[usable] - center) ** 2)))
    if not np.isfinite(scale) or scale < 1e-12:
        raise _ExposureNotReady("标准化时描述子或风格暴露的等权标准差为 0。")
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    out[finite] = (values[finite] - center) / scale
    return out


def _combine_descriptors(standardized: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """同一风格的描述子按权重合成。某只股票缺一部分描述子时，在剩余描述子上重新归一。"""
    valid = np.isfinite(standardized)
    weighted = np.where(valid, weights.reshape(1, -1), 0.0)
    denominator = weighted.sum(axis=1)
    numerator = np.where(valid, standardized * weights.reshape(1, -1), 0.0).sum(axis=1)
    score = np.full(standardized.shape[0], np.nan, dtype=float)
    ok = denominator > 0
    score[ok] = numerator[ok] / denominator[ok]
    return score


def _impute_style(
    score: np.ndarray,
    industry: np.ndarray,
    cap: np.ndarray,
    estimation_universe: np.ndarray,
) -> np.ndarray:
    """一个风格的描述子全部缺失时，用行业暴露和对数市值预测该风格。

    行业暴露行之和为 1，本身带有截距，回归里不再另加常数项。
    """
    filled = score.copy()
    predictor_ok = np.all(np.isfinite(industry), axis=1) & np.isfinite(cap) & (cap > 0)
    observed = estimation_universe & np.isfinite(filled) & predictor_ok
    missing = ~np.isfinite(filled) & predictor_ok
    if not missing.any():
        return filled
    if observed.sum() < IMPUTE_MIN_NAMES:
        fallback = 0.0
        if observed.any():
            fallback = float(np.average(filled[observed], weights=cap[observed]))
        filled[missing] = fallback
        return filled

    log_cap = np.log(cap)
    center = float(np.average(log_cap[observed], weights=cap[observed]))
    scale = float(np.std(log_cap[observed], ddof=0))
    size = np.zeros_like(log_cap) if scale < 1e-12 else (log_cap - center) / scale
    design = np.column_stack([industry, size])
    regression_scale = np.sqrt(cap[observed])
    regression_scale = regression_scale / np.mean(regression_scale)
    beta, *_ = np.linalg.lstsq(
        design[observed] * regression_scale[:, None],
        filled[observed] * regression_scale,
        rcond=None,
    )
    filled[missing] = design[missing] @ beta
    return filled


def _build_raw_styles(
    descriptors: list[np.ndarray],
    descriptor_weights: list[np.ndarray],
    industry: np.ndarray,
    cap: np.ndarray,
    estimation_universe: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """把 9 组原始描述子合成 9 个风格，并标出哪些股票的风格是补出来的。

    返回的布尔数组为 True 时，这只股票至少有一个风格是用行业和对数市值补上的。
    非线性市值还没有生成，它由 Size 变换得到，不记入这个标记。
    """
    styles = []
    imputed_any = np.zeros(cap.shape[0], dtype=bool)
    for raw, weights in zip(descriptors, descriptor_weights):
        raw = np.asarray(raw, dtype=float)
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        if raw.ndim != 2 or raw.shape[0] != cap.shape[0]:
            raise ValueError("单个风格的描述子必须是形状 (N,) 或 (N, D) 的数组。")
        standardized_columns = []
        kept_weights = []
        for column in range(raw.shape[1]):
            try:
                cleaned = _clean_descriptor(raw[:, column], estimation_universe)
                standardized_columns.append(_standardize(cleaned, cap, estimation_universe))
            except _ExposureNotReady:
                continue
            kept_weights.append(float(weights[column]))
        if not standardized_columns:
            combined = np.full(cap.shape[0], np.nan)
        else:
            standardized = np.column_stack(standardized_columns)
            combined = _combine_descriptors(standardized, np.asarray(kept_weights, dtype=float))
        was_missing = ~np.isfinite(combined)
        imputed = _impute_style(combined, industry, cap, estimation_universe)
        imputed_any |= was_missing & np.isfinite(imputed)
        styles.append(_standardize(imputed, cap, estimation_universe))
    return np.column_stack(styles), imputed_any


def _regression_orthogonalize(
    target: np.ndarray,
    control: np.ndarray,
    cap: np.ndarray,
    estimation_universe: np.ndarray,
) -> np.ndarray:
    """按市值平方根权重对一个风格正交，并保持市值加权均值为 0。

    回归权重与后面的因子收益回归一致，正比于市值平方根。控制变量先按这组权重去均值，
    残差就与控制变量在该权重下不相关。截距再用市值权重设定。
    """
    target = np.asarray(target, dtype=float).reshape(-1)
    control = np.asarray(control, dtype=float).reshape(-1)
    usable = (
        estimation_universe
        & np.isfinite(target)
        & np.isfinite(control)
        & np.isfinite(cap)
        & (cap > 0)
    )
    if int(usable.sum()) < 5:
        raise _ExposureNotReady("正交化时估计宇宙内的有效股票太少。")
    regression_weight = np.sqrt(cap[usable])
    regression_weight = regression_weight / regression_weight.sum()
    control_center = control[usable] - np.sum(regression_weight * control[usable])
    denominator = float(np.sum(regression_weight * control_center ** 2))
    if denominator < 1e-18:
        raise _ExposureNotReady("正交化时控制变量没有回归加权波动。")
    slope = float(np.sum(regression_weight * target[usable] * control_center) / denominator)
    cap_weight = cap[usable] / cap[usable].sum()
    intercept = float(np.sum(cap_weight * target[usable]) - slope * np.sum(cap_weight * control[usable]))
    out = np.full(target.shape, np.nan)
    applicable = np.isfinite(target) & np.isfinite(control)
    out[applicable] = target[applicable] - intercept - slope * control[applicable]
    return out


def _finalize_cne5_styles(
    styles: np.ndarray,
    cap: np.ndarray,
    estimation_universe: np.ndarray,
) -> np.ndarray:
    """残差波动率对 Beta 正交，并由 Size 生成非线性市值。

    残差波动率正交之后再标准化，所以它与 Beta 在回归权重下不相关，同时市值加权均值为 0。
    非线性市值先取标准化 Size 的立方，对 Size 正交，再去极值和标准化。去极值发生在正交之后，
    与 Size 的加权相关会留下一个小的残余。
    """
    if styles.shape[1] != CNE5_INPUT_STYLE_COUNT:
        raise ValueError("正交化之前应有 9 个 CNE5 风格。")
    adjusted = styles.copy()
    residual_volatility = _regression_orthogonalize(
        adjusted[:, CNE5_RESVOL_INDEX],
        adjusted[:, CNE5_BETA_INDEX],
        cap,
        estimation_universe,
    )
    adjusted[:, CNE5_RESVOL_INDEX] = _standardize(residual_volatility, cap, estimation_universe)
    non_linear_size = _regression_orthogonalize(
        adjusted[:, CNE5_SIZE_INDEX] ** 3,
        adjusted[:, CNE5_SIZE_INDEX],
        cap,
        estimation_universe,
    )
    non_linear_size = _clean_descriptor(non_linear_size, estimation_universe)
    non_linear_size = _standardize(non_linear_size, cap, estimation_universe)
    return np.column_stack([adjusted, non_linear_size])


def _industry_panel(industry_exposure, n_dates: int, n_names: int) -> np.ndarray:
    """行业暴露收成 (T, N, I)。只有一期 (N, I) 时，每一天使用同一张表。

    时变行业必须传入 (T, N, I)，第 t 行是 t 日收盘的行业暴露。
    """
    industry = _as_float(industry_exposure, "行业暴露")
    if industry.ndim == 2 and industry.shape[0] == n_names:
        return np.broadcast_to(industry, (n_dates, n_names, industry.shape[1])).copy()
    if industry.ndim == 3 and industry.shape[0] == n_dates and industry.shape[1] == n_names:
        return industry.copy()
    raise ValueError("行业暴露的形状必须是 (N, I) 或 (T, N, I)。")


def _check_industry(industry: np.ndarray) -> None:
    if not np.all(np.isfinite(industry)):
        raise ValueError("行业暴露含有缺失值或无穷值。")
    deviation = np.abs(industry.sum(axis=1) - 1.0)
    if np.any(deviation > INDUSTRY_SUM_TOL):
        raise ValueError(f"有 {int(np.sum(deviation > INDUSTRY_SUM_TOL))} 只股票的行业暴露之和不为 1。")
    if np.any(np.all(np.abs(industry) <= 1e-12, axis=0)):
        raise ValueError("存在在全部股票上都是 0 的行业，请从行业暴露中删掉该列。")


def build_cne5_style_exposures(
    stock_return,
    risk_free,
    market_cap,
    industry_exposure,
    volume,
    shares_outstanding,
    fundamental_descriptors,
    listing_days,
    estimation_universe=None,
    annual_sales_per_share=None,
    annual_earnings_per_share=None,
    leverage_components=None,
    halted=None,
) -> dict:
    """计算全部描述子，并返回每个交易日的 10 列 CNE5 风格暴露。

    返回的 style_exposure 形状是 (T, N, 10)，列顺序与 CNE5_STYLE_NAMES 相同，
    已经包含残差波动率正交化和非线性市值。窗口尚未覆盖的日期整行为缺失。
    """
    prepared = build_cne5_descriptors(
        stock_return,
        risk_free,
        market_cap,
        volume,
        shares_outstanding,
        fundamental_descriptors,
        listing_days,
        estimation_universe=estimation_universe,
        annual_sales_per_share=annual_sales_per_share,
        annual_earnings_per_share=annual_earnings_per_share,
        leverage_components=leverage_components,
        halted=halted,
    )
    n_dates, n_names = np.asarray(stock_return).shape
    cap = _panel(market_cap, n_dates, n_names, "市值")
    industry = _industry_panel(industry_exposure, n_dates, n_names)
    if estimation_universe is None:
        universe = np.ones(n_names, dtype=bool)
    else:
        universe = np.asarray(estimation_universe, dtype=bool)
        if universe.shape != (n_names,):
            raise ValueError("估计宇宙掩码的形状必须是 (N,)。")
    style_exposure = np.full((n_dates, n_names, len(CNE5_STYLE_NAMES)), np.nan)
    style_imputed = np.zeros((n_dates, n_names), dtype=bool)
    skipped = 0
    for date in range(n_dates):
        _check_industry(industry[date])
        try:
            raw_styles, imputed_today = _build_raw_styles(
                [item if item.ndim == 2 else item[date] for item in prepared["style_descriptors"]],
                prepared["style_descriptor_weights"],
                industry[date],
                cap[date],
                universe,
            )
            style_exposure[date] = _finalize_cne5_styles(raw_styles, cap[date], universe)
            style_imputed[date] = imputed_today
        except _ExposureNotReady:
            skipped += 1
    if not np.any(np.all(np.isfinite(style_exposure[-1]), axis=1)):
        raise ValueError(
            "样本最后一天的风格暴露无法形成。请检查描述子窗口是否已经覆盖到期末，"
            "以及财务描述子在期末是否大面积缺失。"
        )
    prepared["style_exposure"] = style_exposure
    prepared["style_imputed"] = style_imputed
    prepared["skipped_exposure_days"] = skipped
    return prepared


def estimate_cne5_volatility(
    stock_return,
    risk_free,
    market_cap,
    industry_exposure,
    volume,
    shares_outstanding,
    fundamental_descriptors,
    listing_days,
    estimation_universe=None,
    industry_names=None,
    annual_sales_per_share=None,
    annual_earnings_per_share=None,
    leverage_components=None,
    halted=None,
    is_st=None,
    factor_return=None,
    specific_return=None,
    daily_returns_path=None,
) -> dict:
    """先在本文件算完 10 列 CNE5 风格暴露，再估计因子协方差和特异风险。

    stock_return 是日简单收益。本函数减去无风险利率后，把风格暴露交给波动估计。
    第 t 行风格暴露对应 t 日收盘。因子收益回归用第 t 日收益对第 t-1 日收盘暴露。
    listing_days 是截至当天的上市交易日数，上市当天为 1。换手和 CMRA 用它判断窗口有没有回看满。
    halted 为 True 的日子是停牌：该股票不进入当天的因子回归，特质收益留空；
    复牌日用停牌前的暴露，把整段累计残差除以区间天数的平方根。
    is_st 为 True 的日子是 ST：该股票不进入当天的因子收益回归，仍计算特质收益。
    至少有一个风格由行业和对数市值补出的股票，同样不进入因子收益回归。
    返回值里的 descriptors 是期末那一天的原始描述子。风格暴露的历史在
    build_cne5_style_exposures 的 style_exposure 里。
    """
    prepared = build_cne5_style_exposures(
        stock_return,
        risk_free,
        market_cap,
        industry_exposure,
        volume,
        shares_outstanding,
        fundamental_descriptors,
        listing_days,
        estimation_universe=estimation_universe,
        annual_sales_per_share=annual_sales_per_share,
        annual_earnings_per_share=annual_earnings_per_share,
        leverage_components=leverage_components,
        halted=halted,
    )
    from use4_volatility import estimate_use4_volatility

    stock_return = np.asarray(stock_return, dtype=float)
    risk_free_series = _risk_free_series(risk_free, stock_return.shape[0])
    excess = _simple_excess(stock_return, risk_free_series)
    result = estimate_use4_volatility(
        excess,
        market_cap,
        industry_exposure,
        prepared["style_exposure"],
        estimation_universe=estimation_universe,
        industry_names=industry_names,
        style_names=prepared["style_names"],
        halted=halted,
        total_return=stock_return,
        risk_free=risk_free_series,
        is_st=is_st,
        style_imputed=prepared["style_imputed"],
        factor_return=factor_return,
        specific_return=specific_return,
        daily_returns_path=daily_returns_path,
    )
    result["diagnostics"]["notes"] = prepared["notes"] + result["diagnostics"]["notes"]
    result["descriptors"] = {
        name: (values[-1].copy() if values.ndim == 2 else values.copy())
        for name, values in prepared["descriptors"].items()
    }
    return result
