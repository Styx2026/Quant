# -*- coding: utf-8 -*-
"""波动估计：因子协方差与个股特异风险。

风格暴露由 cne5_descriptors.py 算好后传入，共 10 列：Beta、Momentum、Size、
Earnings Yield、Residual Volatility、Growth、Book-to-Price、Leverage、Liquidity、
Non-linear Size。协方差、Newey-West、特征因子调整、特异风险和体制调整对应
Menchero、Orr、Wang，《The Barra US Equity Model (USE4) Methodology Notes》，
MSCI，2011 年 8 月。本文件不读取数据文件。
"""

from __future__ import annotations

import numpy as np

from cne5_descriptors import (
    CNE5_BETA_INDEX,
    CNE5_RESVOL_INDEX,
    CNE5_SIZE_INDEX,
    CNE5_STYLE_NAMES,
)

# =============================================================================
# 参数
# 改模型行为只改这一段。估计函数在每次调用时读取这里的当前值。
# 半衰期和滞后阶数的单位都是交易日，q 无量纲。数字来自原文表 4.1 和表 5.1。
# =============================================================================

# "USE4S" 偏短周期，对最近的市场更敏感；"USE4L" 偏长周期，预测更稳。
# 这里只切换协方差和特异风险的半衰期。风格因子始终是 CNE5 的 10 个。
MODEL_VARIANT = "USE4S"

# 因子协方差。vol 是因子波动率，corr 是因子相关系数，vra 是波动率体制调整。
FACTOR_PARAMS = {
    "USE4S": {
        "vol_halflife": 84,
        "vol_nw_lags": 5,
        "corr_halflife": 504,
        "corr_nw_lags": 2,
        "vra_halflife": 42,
    },
    "USE4L": {
        "vol_halflife": 252,
        "vol_nw_lags": 5,
        "corr_halflife": 504,
        "corr_nw_lags": 2,
        "vra_halflife": 168,
    },
}

# 特异风险。autocorr 只用于估计自相关系数，波动率本身用 vol_halflife。
SPECIFIC_PARAMS = {
    "USE4S": {
        "vol_halflife": 84,
        "nw_lags": 5,
        "autocorr_halflife": 252,
        "shrinkage_q": 0.1,
        "vra_halflife": 42,
    },
    "USE4L": {
        "vol_halflife": 252,
        "nw_lags": 5,
        "autocorr_halflife": 252,
        "shrinkage_q": 0.1,
        "vra_halflife": 168,
    },
}

# 至少需要多少个有效交易日才估计协方差。短于相关系数半衰期时仍会计算，但抽样误差更大。
MIN_HISTORY_DAYS = 60
# 当天进入回归的股票数至少要比因子数多出这么多，否则该日因子收益记为缺失。
MIN_NAMES_BUFFER = 5

# 行业暴露按行求和后，与 1 的允许偏差。
INDUSTRY_SUM_TOL = 1e-6

# 特征因子风险调整。USE4 生产模型用的是较温和的模拟调整（原文式 B7），
# 不是把抛物线拟合再放大 1.4 倍的式 B8。后者保留为可选项。
EIGEN_METHOD = "simulated"
N_EIGEN_SIMULATIONS = 500
EIGEN_SEED = 42
# None 表示模拟长度等于相关系数指数权重的有效样本量。
EIGEN_SIM_PERIODS = None
EIGEN_SCALED_A = 1.4
EIGEN_PARABOLA_SKIP = 15

# 体制调整在启用某一天的偏差统计之前，要求该序列至少已有这么多期有效观测。
VRA_MIN_OBS = 42
VRA_MIN_NAMES = 10

# 特异风险里时间序列与结构模型的混合权重。原文只说明了定性规则，
# 没有给出封闭公式，下面四组阈值把规则写成可调整的参数。
# 观测数达到 FULL 则历史长度权重为 1，不超过 ZERO 则为 0，中间线性插值。
GAMMA_OBS_FULL = 252
GAMMA_OBS_ZERO = 42
# 峰度不高于 FULL 则不因厚尾降权；不低于 ZERO 则厚尾权重为 0。正态峰度是 3。
GAMMA_KURTOSIS_FULL = 15.0
GAMMA_KURTOSIS_ZERO = 80.0
# 精确为零的特异收益占比。用来识别长时间不交易、收益挤在少数交易日的股票。
GAMMA_ZERO_FULL = 0.10
GAMMA_ZERO_ZERO = 0.50
# 结构模型优先使用 gamma 达到该阈值的股票；数量不够时再按 gamma 从高到低补足。
STRUCTURAL_GAMMA_MIN = 0.999
STRUCTURAL_MIN_NAMES = 30
# 市值分组数量。贝叶斯收缩的先验是股票所在市值分位内部的市值加权平均特异波动。
N_SIZE_DECILES = 10

# Newey-West 修正项如果因为负自相关而过小，方差乘数不允许低于这个正数。
SPECIFIC_NW_FLOOR = 0.01

# True 时把主要步骤打印到标准输出，便于观察长样本的进度。
VERBOSE = False


def _log(message: str) -> None:
    if VERBOSE:
        print(message)


def _validate_parameters() -> dict:
    """检查参数区，并返回当前变体的因子参数和特异风险参数。"""
    if MODEL_VARIANT not in FACTOR_PARAMS or MODEL_VARIANT not in SPECIFIC_PARAMS:
        known = "、".join(FACTOR_PARAMS)
        raise ValueError(f"MODEL_VARIANT 只能是 {known}，当前是 {MODEL_VARIANT!r}。")
    factor = FACTOR_PARAMS[MODEL_VARIANT]
    specific = SPECIFIC_PARAMS[MODEL_VARIANT]
    for name, value in {**{f"因子/{k}": v for k, v in factor.items()},
                        **{f"特异/{k}": v for k, v in specific.items()}}.items():
        if name.endswith("lags"):
            if int(value) != value or value < 0:
                raise ValueError(f"{name} 必须是非负整数。")
        elif value <= 0:
            raise ValueError(f"{name} 必须为正。")
    if EIGEN_METHOD not in ("simulated", "scaled"):
        raise ValueError("EIGEN_METHOD 只能是 'simulated' 或 'scaled'。")
    if N_EIGEN_SIMULATIONS < 1:
        raise ValueError("N_EIGEN_SIMULATIONS 至少为 1。")
    if GAMMA_OBS_FULL <= GAMMA_OBS_ZERO:
        raise ValueError("GAMMA_OBS_FULL 必须大于 GAMMA_OBS_ZERO。")
    if GAMMA_KURTOSIS_ZERO <= GAMMA_KURTOSIS_FULL:
        raise ValueError("GAMMA_KURTOSIS_ZERO 必须大于 GAMMA_KURTOSIS_FULL。")
    if GAMMA_ZERO_ZERO <= GAMMA_ZERO_FULL:
        raise ValueError("GAMMA_ZERO_ZERO 必须大于 GAMMA_ZERO_FULL。")
    if N_SIZE_DECILES < 1:
        raise ValueError("N_SIZE_DECILES 至少为 1。")
    return {"factor": factor, "specific": specific}


def _as_float(array, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.size == 0:
        raise ValueError(f"{name} 是空的。")
    return values


def _calendar_weights(valid: np.ndarray, halflife: float) -> np.ndarray:
    """按日历距离计算指数权重，权重和为 1。

    最新一天的年龄是 0，权重最大。缺失日的权重先置零，再在有效日上归一化。
    这样半衰期按真实交易日流逝，不会因为中间某天回归失败就把前后两天当成相邻。
    """
    count = valid.shape[0]
    age = np.arange(count, dtype=float)[::-1]
    raw = np.exp(-np.log(2.0) * age / halflife)
    raw = np.where(valid, raw, 0.0)
    total = raw.sum()
    if total <= 0:
        raise ValueError("指数加权时没有有效观测。")
    return raw / total


def _effective_sample_size(weights: np.ndarray) -> float:
    """有效样本量 (sum w)^2 / sum(w^2)。权重和为 1 时就是 1 / sum(w^2)。"""
    return float((weights.sum() ** 2) / np.sum(weights ** 2))


def _project_correlation(matrix: np.ndarray) -> np.ndarray:
    """把数值上可能不正定的矩阵投影成相关系数矩阵。

    Newey-West 的交叉项不保证半正定。这里先把负特征值截断，再把对角线缩回 1，
    因此只修正相关结构，不在这一步决定因子波动率。
    """
    sym = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(sym)
    values = np.clip(values, 1e-12, None)
    repaired = (vectors * values) @ vectors.T
    scale = np.sqrt(np.clip(np.diag(repaired), 1e-18, None))
    repaired = repaired / np.outer(scale, scale)
    np.fill_diagonal(repaired, 1.0)
    return 0.5 * (repaired + repaired.T)


def _weighted_correlation(
    left: np.ndarray,
    right: np.ndarray,
    cap: np.ndarray,
    mask: np.ndarray,
) -> float:
    """市值平方根加权相关系数，用来核对正交化是否按回归权重成立。"""
    usable = mask & np.isfinite(left) & np.isfinite(right) & np.isfinite(cap) & (cap > 0)
    if int(usable.sum()) < 5:
        return np.nan
    weights = np.sqrt(cap[usable])
    weights = weights / weights.sum()
    left_center = left[usable] - np.sum(weights * left[usable])
    right_center = right[usable] - np.sum(weights * right[usable])
    denominator = np.sqrt(np.sum(weights * left_center ** 2) * np.sum(weights * right_center ** 2))
    if not np.isfinite(denominator) or denominator < 1e-18:
        return np.nan
    return float(np.sum(weights * left_center * right_center) / denominator)


def _constrained_wls(
    exposures: np.ndarray,
    asset_return: np.ndarray,
    cap: np.ndarray,
    constraint: np.ndarray,
) -> np.ndarray:
    """带线性约束的加权最小二乘，用来估计一天的因子收益。

    原文第 3.1 节假设特异方差与市值平方根成反比，所以加权最小二乘的权重
    v_n 与 sqrt(市值) 成正比。实现时把每一行乘以 sqrt(v_n)，也就是市值的 1/4 次方，
    普通最小二乘就等价于这个加权问题。

    国家因子与“行业暴露之和为 1”完全共线。约束是市值加权的行业因子收益之和为 0
    （原文式 3.3）。做法是取约束向量的零空间作为自由参数，约束会被精确满足。
    """
    regression_weight = np.sqrt(cap)
    row_scale = np.sqrt(regression_weight)
    row_scale = row_scale / np.mean(row_scale)
    constraint_norm = np.linalg.norm(constraint)
    if constraint_norm < 1e-14:
        beta, *_ = np.linalg.lstsq(
            exposures * row_scale[:, None],
            asset_return * row_scale,
            rcond=None,
        )
        return beta

    basis, _ = np.linalg.qr(constraint.reshape(-1, 1) / constraint_norm, mode="complete")
    null_space = basis[:, 1:]
    design = (exposures @ null_space) * row_scale[:, None]
    target = asset_return * row_scale
    theta, *_ = np.linalg.lstsq(design, target, rcond=None)
    return null_space @ theta


def _regression_day(
    asset_return: np.ndarray,
    cap: np.ndarray,
    industry: np.ndarray,
    styles: np.ndarray,
    estimation_universe: np.ndarray,
    exclude: np.ndarray | None = None,
    leave_regression: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """估计一天的因子收益，并给出当天正常交易股票的特异收益。

    因子收益只用估计宇宙里、且没有被排除的股票。停牌日和复牌第一天不进入回归，
    当天的特质收益先留空；复牌日的特质收益在全部因子收益估计完后另算。
    ST，以及仍有风格由行业和对数市值补出的股票，也不进入回归，但只要暴露和收益有效，
    仍用同一组因子收益计算残差。宇宙外的正常交易股票同样只算残差、不进回归。
    """
    n_names = asset_return.shape[0]
    n_industry = industry.shape[1]
    n_style = styles.shape[1]
    if exclude is None:
        exclude = np.zeros(n_names, dtype=bool)
    if leave_regression is None:
        leave_regression = np.zeros(n_names, dtype=bool)
    country = np.ones(n_names, dtype=float)
    exposures = np.column_stack([country, industry, styles])
    finite_exposure = np.all(np.isfinite(exposures), axis=1)
    in_regression = (
        estimation_universe
        & finite_exposure
        & np.isfinite(asset_return)
        & np.isfinite(cap)
        & (cap > 0)
        & ~exclude
        & ~leave_regression
    )
    n_factors = exposures.shape[1]
    factor_return = np.full(n_factors, np.nan)
    if in_regression.sum() < n_factors + MIN_NAMES_BUFFER:
        specific = np.full(n_names, np.nan)
        return factor_return, specific, exposures

    industry_cap = cap[in_regression] @ industry[in_regression]
    industry_cap = industry_cap / industry_cap.sum()
    # 约束只压在行业因子上：国家因子和风格因子的约束系数是 0。
    constraint = np.concatenate([np.zeros(1), industry_cap, np.zeros(n_style)])
    factor_return = _constrained_wls(
        exposures[in_regression],
        asset_return[in_regression],
        cap[in_regression],
        constraint,
    )
    specific = np.full(n_names, np.nan)
    predictable = finite_exposure & np.isfinite(asset_return) & ~exclude
    specific[predictable] = asset_return[predictable] - exposures[predictable] @ factor_return
    return factor_return, specific, exposures


def _resume_spell_start(halted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """复牌第一天，以及这一轮停牌的第一天。

    停牌标记为 True 的日子属于停牌。紧接着的第一个 False 是复牌日。
    样本结束时仍在停牌的股票没有复牌日。
    """
    resume = np.zeros(halted.shape, dtype=bool)
    spell_start = np.full(halted.shape, -1, dtype=int)
    active = np.full(halted.shape[1], -1, dtype=int)
    for date in range(halted.shape[0]):
        began = halted[date] & (active < 0)
        active[began] = date
        ended = ~halted[date] & (active >= 0)
        resume[date, ended] = True
        spell_start[date, ended] = active[ended]
        active[ended] = -1
    return resume, spell_start


def _cumulative_simple(values: np.ndarray) -> np.ndarray:
    """把简单收益连乘成累计收益。缺失日不改变连乘结果，相当于该日价格没有单独记录。"""
    finite = np.isfinite(values)
    growth = np.prod(np.where(finite, 1.0 + values, 1.0), axis=0)
    if np.isscalar(growth):
        return float(growth - 1.0) if np.any(finite) else np.nan
    result = growth - 1.0
    result = np.where(np.any(finite, axis=0), result, np.nan)
    return result


def _assign_resume_specific(
    specific_return: np.ndarray,
    factor_return: np.ndarray,
    total_return: np.ndarray,
    risk_free: np.ndarray | None,
    halted: np.ndarray,
    industry_static: np.ndarray | None,
    industry_panel: np.ndarray | None,
    style_static: np.ndarray | None,
    style_panel: np.ndarray | None,
) -> tuple[int, int]:
    """在复牌日写入缩放后的特质收益 u = U / sqrt(τ)。

    U = R - X' Σ f_t。累加从停牌第一天到复牌日，两端都包含。
    R 是复牌收盘相对停牌前最后一个有效收盘的累计收益。日度因子回归用的是超额收益，
    所以这里先减去同一区间的累计无风险收益，使 R 与 f_t 同一口径。
    X 用停牌前一日收盘的暴露，即停牌开始前一行。样本从停牌开始、没有前一行时，用停牌第一天的暴露。
    τ 是这个区间的交易日数。停牌日的特质收益保持缺失。
    """
    resume, spell_start = _resume_spell_start(halted)
    filled = 0
    missing = 0
    for date in range(halted.shape[0]):
        names = np.flatnonzero(resume[date])
        if names.size == 0:
            continue
        starts = spell_start[date, names]
        for start in np.unique(starts):
            group = names[starts == start]
            start = int(start)
            tau = date - start + 1
            factor_window = factor_return[start:date + 1]
            if not np.all(np.isfinite(factor_window)):
                missing += int(group.size)
                continue
            factor_sum = factor_window.sum(axis=0)
            price_return = _cumulative_simple(total_return[start:date + 1, group])
            if risk_free is None:
                cumulative = price_return
            else:
                cumulative = price_return - _cumulative_simple(risk_free[start:date + 1])
            exposure_date = start - 1 if start > 0 else start
            industry = industry_static if industry_static is not None else industry_panel[exposure_date]
            styles = style_static if style_static is not None else style_panel[exposure_date]
            design = np.column_stack([
                np.ones(group.size),
                industry[group],
                styles[group],
            ])
            usable = np.all(np.isfinite(design), axis=1) & np.isfinite(cumulative)
            missing += int((~usable).sum())
            if not np.any(usable):
                continue
            residual = cumulative[usable] - design[usable] @ factor_sum
            specific_return[date, group[usable]] = residual / np.sqrt(tau)
            filled += int(usable.sum())
    return filled, missing


def _ew_mean_cov(panel: np.ndarray, halflife: float) -> tuple[np.ndarray, np.ndarray]:
    """完整面板上的指数加权均值和协方差。panel 不能含 NaN。"""
    valid = np.ones(panel.shape[0], dtype=bool)
    weights = _calendar_weights(valid, halflife)
    mean = weights @ panel
    centered = panel - mean
    covariance = (centered * weights[:, None]).T @ centered
    return mean, 0.5 * (covariance + covariance.T)


def _em_impute_factor_returns(factor_return: np.ndarray, halflife: float) -> np.ndarray:
    """用 EM 算法填补“同一天里只缺失部分因子”的因子收益。

    原文第 4.1 节用 Dempster、Laird、Rubin (1977) 的 EM 算法处理缺失因子收益，
    并保持协方差半正定。整行都缺失的日期是回归失败日，没有当日信息，不在这里编造，
    后续 Newey-West 会跳过这些日期。
    """
    observed = np.isfinite(factor_return)
    if observed.all() or not observed.any(axis=1).any():
        return factor_return.copy()
    partial = observed.any(axis=1) & ~observed.all(axis=1)
    if not partial.any():
        return factor_return.copy()

    completed = np.where(observed, factor_return, 0.0)
    column_sum = observed.sum(axis=0)
    column_mean = np.divide(
        np.where(observed, factor_return, 0.0).sum(axis=0),
        np.maximum(column_sum, 1),
    )
    completed[~observed] = np.take(column_mean, np.where(~observed)[1])
    missing = ~observed

    for _ in range(100):
        usable_rows = observed.any(axis=1)
        mean, covariance = _ew_mean_cov(completed[usable_rows], halflife)
        covariance = covariance + np.eye(covariance.shape[0]) * 1e-12
        updated = completed.copy()
        largest_change = 0.0
        for date in np.flatnonzero(partial):
            miss = missing[date]
            keep = ~miss
            conditional = mean[miss]
            if keep.any():
                slope = np.linalg.solve(
                    covariance[np.ix_(keep, keep)],
                    factor_return[date, keep] - mean[keep],
                )
                conditional = conditional + covariance[np.ix_(miss, keep)] @ slope
            largest_change = max(largest_change, np.max(np.abs(conditional - updated[date, miss])))
            updated[date, miss] = conditional
            updated[date, keep] = factor_return[date, keep]
        completed = updated
        if largest_change < 1e-10:
            break
    # 整行缺失的日期恢复为 NaN，避免把“回归没做成”伪装成 0 收益。
    completed[~observed.any(axis=1)] = np.nan
    return completed


def _newey_west_covariance(panel: np.ndarray, halflife: float, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """指数加权协方差加上 Bartlett 权重的 Newey-West 修正。

    滞后 0 项是指数加权协方差。滞后 d 项使用相距 d 个交易日、两天都有效的观测，
    权重放在较新的那一天，并用这些配对的权重和重新归一，使各项的量纲与滞后 0 项一致。
    Bartlett 权重是 1 - d / (L + 1)。返回值第二个矩阵是没有自相关修正的滞后 0 协方差，
    当 Newey-West 把某个方差压成非正数时用它回退。
    """
    valid = np.all(np.isfinite(panel), axis=1)
    weights = _calendar_weights(valid, halflife)
    observed = np.where(valid[:, None], panel, 0.0)
    mean = (weights[:, None] * observed).sum(axis=0)
    centered = np.where(valid[:, None], panel - mean, 0.0)
    gamma0 = (centered * weights[:, None]).T @ centered
    covariance = gamma0.copy()
    for lag in range(1, lags + 1):
        pair = valid[lag:] & valid[:-lag]
        pair_weight = np.where(pair, weights[lag:], 0.0)
        denominator = pair_weight.sum()
        if denominator <= 0:
            continue
        cross = (centered[lag:] * pair_weight[:, None]).T @ centered[:-lag] / denominator
        bartlett = 1.0 - lag / (lags + 1.0)
        covariance += bartlett * (cross + cross.T)
    covariance = 0.5 * (covariance + covariance.T)
    return covariance, 0.5 * (gamma0 + gamma0.T)


def _factor_covariance_base(factor_return: np.ndarray, factor_params: dict, notes: list[str]) -> tuple[np.ndarray, float]:
    """合成调整前的因子协方差 F0，对应原文式 (4.1)。

    相关系数用较长的半衰期，波动率用较短的半衰期。两条序列各自做 Newey-West。
    相关矩阵决定哪些因子会一起动，短半衰期波动率则让方差水平跟上最近的市场。
    """
    valid_days = np.all(np.isfinite(factor_return), axis=1)
    if valid_days.sum() < MIN_HISTORY_DAYS:
        raise ValueError(
            f"有效因子收益只有 {int(valid_days.sum())} 天，少于 MIN_HISTORY_DAYS={MIN_HISTORY_DAYS}。"
        )
    correlation_cov, correlation_raw = _newey_west_covariance(
        factor_return,
        factor_params["corr_halflife"],
        int(factor_params["corr_nw_lags"]),
    )
    raw_variance = np.diag(correlation_raw).copy()
    adjusted_variance = np.diag(correlation_cov).copy()
    bad_diagonal = adjusted_variance <= 1e-18
    adjusted_variance[bad_diagonal] = np.maximum(raw_variance[bad_diagonal], 1e-18)
    correlation_cov[np.diag_indices_from(correlation_cov)] = adjusted_variance
    scale = np.sqrt(np.clip(np.diag(correlation_cov), 1e-18, None))
    correlation = _project_correlation(correlation_cov / np.outer(scale, scale))

    variance_cov, variance_raw = _newey_west_covariance(
        factor_return,
        factor_params["vol_halflife"],
        int(factor_params["vol_nw_lags"]),
    )
    variance = np.diag(variance_cov).copy()
    fallback = np.diag(variance_raw)
    replace = variance <= 1e-18
    if replace.any():
        variance[replace] = np.maximum(fallback[replace], 1e-18)
        names = np.flatnonzero(replace)
        notes.append(
            "因子 " + "、".join(str(int(i)) for i in names) + " 的 Newey-West 方差非正，已退回指数加权方差。"
        )
    if np.any(variance <= 1e-18):
        raise ValueError("存在方差为 0 的因子，无法构造协方差。请检查该因子的收益是否恒为常数。")
    volatility = np.sqrt(variance)
    base = correlation * np.outer(volatility, volatility)
    base = 0.5 * (base + base.T)
    weights = _calendar_weights(valid_days, factor_params["corr_halflife"])
    return base, _effective_sample_size(weights)


def _scaled_eigen_bias(simulated_bias: np.ndarray) -> np.ndarray:
    """原文式 (B8)：抛物线拟合后，把相对 1 的偏离放大 EIGEN_SCALED_A 倍。

    拟合时不使用波动最小的前 EIGEN_PARABOLA_SKIP 个特征因子，用来避开原文图 4.3
    左侧的锯齿。USE4 正文最终没有采用这套放大调整。
    """
    count = simulated_bias.shape[0]
    skip = min(EIGEN_PARABOLA_SKIP, max(count - 3, 0))
    position = np.arange(count, dtype=float)
    if position[skip:].size < 3:
        return simulated_bias.copy()
    coefficient = np.polyfit(position[skip:], simulated_bias[skip:], deg=2)
    fitted = np.polyval(coefficient, position)
    scaled = EIGEN_SCALED_A * (fitted - 1.0) + 1.0
    return np.clip(scaled, 1e-3, None)


def _eigenfactor_adjust(base_covariance: np.ndarray, effective_n: float, notes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """特征因子风险调整，对应原文附录 B 的式 (B7)、(B9)、(B10)。

    低波动特征组合的样本特征值系统性偏低，优化器又会主动使用这些方向，
    所以优化组合的风险会被低估。这里把 F0 暂时当成真实协方差，模拟同样长度的
    因子收益，再看样本特征值相对真实特征值偏低多少，最后按这个比例放大。

    模拟长度用相关系数估计的有效样本量：优化偏差主要来自相关矩阵的抽样误差，
    而相关矩阵用的是较长的半衰期。每条路径上重估的是等权样本协方差，用来匹配
    这个有效样本量；没有在每条路径上重复 Newey-West。
    """
    sym = 0.5 * (base_covariance + base_covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(sym)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    truth = (eigenvectors * eigenvalues) @ eigenvectors.T
    truth = 0.5 * (truth + truth.T)
    n_factors = eigenvalues.shape[0]
    if EIGEN_SIM_PERIODS is None:
        periods = max(int(round(effective_n)), n_factors + 2)
    else:
        periods = max(int(EIGEN_SIM_PERIODS), n_factors + 2)
    generator = np.random.default_rng(EIGEN_SEED)
    bias_sum = np.zeros(n_factors)
    scale = np.sqrt(eigenvalues)
    _log(f"特征因子调整：{N_EIGEN_SIMULATIONS} 次模拟，每条 {periods} 期，{n_factors} 个因子。")
    for _ in range(N_EIGEN_SIMULATIONS):
        # 先在互不相关的特征因子坐标上抽样，再旋转回原始因子坐标。真实协方差就是 truth。
        eigen_draws = generator.standard_normal((periods, n_factors)) * scale
        simulated = eigen_draws @ eigenvectors.T
        simulated -= simulated.mean(axis=0)
        sample = (simulated.T @ simulated) / periods
        sample_values, sample_vectors = np.linalg.eigh(sample)
        sample_values = np.maximum(sample_values, 1e-18)
        true_variance = np.einsum("ik,ij,jk->k", sample_vectors, truth, sample_vectors)
        bias_sum += np.sqrt(np.maximum(true_variance, 0.0) / sample_values)
    bias = bias_sum / N_EIGEN_SIMULATIONS
    if EIGEN_METHOD == "scaled":
        bias = _scaled_eigen_bias(bias)
        notes.append("特征因子调整使用了放大后的式 B8；USE4 生产模型使用的是式 B7。")
    adjusted_values = (bias ** 2) * eigenvalues
    adjusted = (eigenvectors * adjusted_values) @ eigenvectors.T
    return 0.5 * (adjusted + adjusted.T), bias


def _pit_volatility_block(panel: np.ndarray, halflife: float, min_obs: int) -> np.ndarray:
    n_dates, n_series = panel.shape
    decay = np.exp(-np.log(2.0) / halflife)
    weight_sum = np.zeros(n_series)
    weighted_sum = np.zeros(n_series)
    weighted_square = np.zeros(n_series)
    n_obs = np.zeros(n_series, dtype=int)
    forecast = np.full((n_dates, n_series), np.nan)
    for date, current in enumerate(panel):
        ready = (n_obs >= min_obs) & (weight_sum > 0)
        if np.any(ready):
            mean = np.zeros(n_series)
            mean[ready] = weighted_sum[ready] / weight_sum[ready]
            variance = np.full(n_series, np.nan)
            variance[ready] = weighted_square[ready] / weight_sum[ready] - mean[ready] ** 2
            forecast[date, ready] = np.sqrt(np.maximum(variance[ready], 0.0))
        finite = np.isfinite(current)
        weight_sum *= decay
        weighted_sum *= decay
        weighted_square *= decay
        weight_sum[finite] += 1.0
        weighted_sum[finite] += current[finite]
        weighted_square[finite] += current[finite] ** 2
        n_obs[finite] += 1
    return forecast


def _pit_volatility(panel: np.ndarray, halflife: float, min_obs: int) -> np.ndarray:
    """每个时点开盘前的一日波动预测，严格不使用当天及以后的收益。

    第 t 行只使用 0 到 t-1 行。缺失点不新增观测，但仍然按半衰期衰减，
    因此时间是按日历而不是按“有效观测序号”流逝的。这里不做 Newey-West，
    因为它服务的是一天的偏差统计，不是多日预测期。
    """
    n_series = panel.shape[1]
    block = 400
    if n_series <= block:
        return _pit_volatility_block(panel, halflife, min_obs)
    forecast = np.empty(panel.shape, dtype=float)
    for start in range(0, n_series, block):
        stop = start + block
        forecast[:, start:stop] = _pit_volatility_block(panel[:, start:stop], halflife, min_obs)
    return forecast


def _ewma_of_finite(values: np.ndarray, halflife: float) -> float:
    """对含缺失的时间序列做指数加权平均，最近的有效观测权重最大。"""
    valid_index = np.flatnonzero(np.isfinite(values))
    if valid_index.size == 0:
        return np.nan
    age = (valid_index[-1] - valid_index).astype(float)
    weights = np.exp(-np.log(2.0) * age / halflife)
    weights /= weights.sum()
    return float(weights @ values[valid_index])


def _factor_volatility_multiplier(factor_return: np.ndarray, factor_params: dict, notes: list[str]) -> float:
    """因子波动率体制调整的乘数 λ_F，对应原文式 (4.3) 到 (4.5)。

    每天先看全部因子的标准化收益平方的截面均值。它大于 1，表示当天的一日波动
    预测整体偏小。再对这个序列做指数加权，并开平方，得到波动率乘数。
    整个因子协方差最后乘以 λ_F 的平方，相关系数保持不变。
    """
    one_day = _pit_volatility(
        factor_return,
        factor_params["vol_halflife"],
        VRA_MIN_OBS,
    )
    bias_square = np.full(factor_return.shape[0], np.nan)
    for date in range(factor_return.shape[0]):
        current = factor_return[date]
        volatility = one_day[date]
        usable = np.isfinite(current) & np.isfinite(volatility) & (volatility > 0)
        if usable.sum() == 0:
            continue
        bias_square[date] = np.mean((current[usable] / volatility[usable]) ** 2)
    smoothed = _ewma_of_finite(bias_square, factor_params["vra_halflife"])
    if not np.isfinite(smoothed) or smoothed <= 0:
        notes.append("因子波动率体制调整的有效样本不足，乘数按 1 处理。")
        return 1.0
    return float(np.sqrt(smoothed))


def _specific_time_series_block(specific_return: np.ndarray, specific_params: dict) -> dict[str, np.ndarray]:
    n_dates, n_names = specific_return.shape
    valid = np.isfinite(specific_return)
    observed = np.where(valid, specific_return, 0.0)
    age = np.arange(n_dates, dtype=float)[::-1]
    variance_weight = np.exp(-np.log(2.0) * age / specific_params["vol_halflife"])
    dependence_weight = np.exp(-np.log(2.0) * age / specific_params["autocorr_halflife"])

    def _weighted_center(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        applied = weight[:, None] * valid
        weight_sum = applied.sum(axis=0)
        safe_sum = np.maximum(weight_sum, 1e-18)
        mean = (applied * observed).sum(axis=0) / safe_sum
        centered = np.where(valid, specific_return - mean, 0.0)
        variance = (applied * centered ** 2).sum(axis=0) / safe_sum
        return centered, np.maximum(variance, 0.0), weight_sum

    centered_var, variance, variance_weight_sum = _weighted_center(variance_weight)
    centered_rho, variance_rho, _ = _weighted_center(dependence_weight)
    multiplier = np.ones(n_names)
    lags = int(specific_params["nw_lags"])
    for lag in range(1, lags + 1):
        pair = valid[lag:] & valid[:-lag]
        applied = dependence_weight[lag:, None] * pair
        denominator = np.maximum(applied.sum(axis=0), 1e-18)
        autocovariance = (applied * centered_rho[lag:] * centered_rho[:-lag]).sum(axis=0) / denominator
        autocorrelation = np.zeros(n_names)
        positive = variance_rho > 1e-18
        autocorrelation[positive] = autocovariance[positive] / variance_rho[positive]
        bartlett = 1.0 - lag / (lags + 1.0)
        multiplier = multiplier + 2.0 * bartlett * autocorrelation
    multiplier = np.maximum(multiplier, SPECIFIC_NW_FLOOR)

    fourth = (variance_weight[:, None] * valid * centered_var ** 4).sum(axis=0)
    fourth = fourth / np.maximum(variance_weight_sum, 1e-18)
    kurtosis = np.full(n_names, np.nan)
    positive = variance > 1e-18
    kurtosis[positive] = fourth[positive] / variance[positive] ** 2
    n_obs = valid.sum(axis=0).astype(float)
    zero_count = (valid & (observed == 0.0)).sum(axis=0).astype(float)
    zero_fraction = np.zeros(n_names)
    has_obs = n_obs > 0
    zero_fraction[has_obs] = zero_count[has_obs] / n_obs[has_obs]
    return {
        "variance": variance,
        "nw_multiplier": multiplier,
        "volatility": np.sqrt(np.maximum(variance * multiplier, 0.0)),
        "n_obs": n_obs,
        "kurtosis": kurtosis,
        "zero_fraction": zero_fraction,
    }


def _specific_time_series(specific_return: np.ndarray, specific_params: dict) -> dict[str, np.ndarray]:
    """从特异收益时间序列估计每只股票的波动、自相关修正、峰度和零收益占比。

    波动率用 vol_halflife。自相关系数用更长的 autocorr_halflife，再按 Newey-West
    串成方差乘数 C。原文式 (5.2) 的时间序列特异方差是 C 乘以指数加权方差。
    峰度沿用波动率的权重，用来判断时间序列是否厚尾到不可靠。
    """
    n_names = specific_return.shape[1]
    block = 400
    if n_names <= block:
        return _specific_time_series_block(specific_return, specific_params)
    parts = [
        _specific_time_series_block(specific_return[:, start : start + block], specific_params)
        for start in range(0, n_names, block)
    ]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def _between(value: np.ndarray, low: float, high: float) -> np.ndarray:
    """low 及以下得到 0，high 及以上得到 1，中间线性变化。"""
    if high <= low:
        raise ValueError("线性插值的上界必须大于下界。")
    return np.clip((value - low) / (high - low), 0.0, 1.0)


def _specific_gamma(stats: dict[str, np.ndarray]) -> np.ndarray:
    """时间序列预测的可信度 γ，取值 0 到 1。原文式 (5.5) 用它混合结构模型。

    三个条件同时变差才会把 γ 打到 0：历史太短、峰度过高、零收益过多。
    大部分历史完整、峰度普通的股票会得到 1，与原文“多数股票 γ 为 1”一致。
    样本总长度本身短于 GAMMA_OBS_FULL 时，即便没有缺失，γ 也会低于 1，
    此时预测会向结构模型靠拢。这是短历史下的预期结果，不是数据错误。
    """
    length_score = _between(stats["n_obs"], GAMMA_OBS_ZERO, GAMMA_OBS_FULL)
    kurtosis = np.where(np.isfinite(stats["kurtosis"]), stats["kurtosis"], GAMMA_KURTOSIS_ZERO)
    # 观测太少时峰度没有意义，不让它单独把权重打成 1。
    kurtosis = np.where(stats["n_obs"] >= 4, kurtosis, GAMMA_KURTOSIS_ZERO)
    tail_score = 1.0 - _between(kurtosis, GAMMA_KURTOSIS_FULL, GAMMA_KURTOSIS_ZERO)
    zero_score = 1.0 - _between(stats["zero_fraction"], GAMMA_ZERO_FULL, GAMMA_ZERO_ZERO)
    return length_score * tail_score * zero_score


def _structural_volatility(
    time_series_vol: np.ndarray,
    gamma: np.ndarray,
    industry: np.ndarray,
    styles: np.ndarray,
    cap: np.ndarray,
    estimation_universe: np.ndarray,
    notes: list[str],
) -> tuple[np.ndarray, float]:
    """把对数特异波动回归到行业和风格上，得到结构预测。原文式 (5.3)、(5.4)。

    国家因子与行业暴露共线，所以回归元是行业加风格，不再放国家因子。
    只在估计宇宙、且 γ 足够高的股票上拟合。若这样的股票太少，则按 γ 从高到低
    取足 STRUCTURAL_MIN_NAMES 只，并在诊断信息里说明。

    指数化会带来 Jensen 偏差。原文的 E0 略大于 1，但没有给公式。这里用回归权重下
    exp(残差) 的加权平均，也就是 Duan (1983) 的涂抹估计。
    """
    n_names = time_series_vol.shape[0]
    positive = np.isfinite(time_series_vol) & (time_series_vol > 0)
    cap_ok = np.isfinite(cap) & (cap > 0)
    exposure_ok = np.all(np.isfinite(industry), axis=1) & np.all(np.isfinite(styles), axis=1)
    eligible = estimation_universe & positive & cap_ok & exposure_ok & (gamma >= STRUCTURAL_GAMMA_MIN)
    if eligible.sum() < STRUCTURAL_MIN_NAMES:
        candidates = np.flatnonzero(estimation_universe & positive & cap_ok & exposure_ok)
        if candidates.size < max(industry.shape[1] + styles.shape[1] + 2, 8):
            notes.append("可靠股票太少，结构模型没有拟合，特异风险只使用时间序列。")
            return np.full(n_names, np.nan), np.nan
        order = candidates[np.argsort(-gamma[candidates], kind="mergesort")]
        eligible = np.zeros(n_names, dtype=bool)
        eligible[order[: min(STRUCTURAL_MIN_NAMES, order.size)]] = True
        notes.append(
            f"γ 达到 {STRUCTURAL_GAMMA_MIN} 的股票不足，结构模型改用 γ 最高的 {int(eligible.sum())} 只股票。"
        )

    design = np.column_stack([industry, styles])
    response = np.log(time_series_vol[eligible])
    regression_scale = np.sqrt(cap[eligible])
    regression_scale = regression_scale / np.mean(regression_scale)
    beta, *_ = np.linalg.lstsq(design[eligible] * regression_scale[:, None], response * regression_scale, rcond=None)
    fitted = design[eligible] @ beta
    smearing_weight = regression_scale / regression_scale.sum()
    scale_e0 = float(smearing_weight @ np.exp(response - fitted))
    if not np.isfinite(scale_e0) or scale_e0 <= 0:
        scale_e0 = 1.0
        notes.append("结构模型的指数化修正无效，E0 按 1 处理。")
    prediction = np.full(n_names, np.nan)
    can_predict = cap_ok & exposure_ok
    prediction[can_predict] = scale_e0 * np.exp(design[can_predict] @ beta)
    return prediction, scale_e0


def _blend(time_series_vol: np.ndarray, structural_vol: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """原文式 (5.5)。某一边缺失时用另一边，避免把缺失传染成整只股票没有预测。"""
    blended = np.full(time_series_vol.shape, np.nan)
    both = np.isfinite(time_series_vol) & np.isfinite(structural_vol)
    blended[both] = gamma[both] * time_series_vol[both] + (1.0 - gamma[both]) * structural_vol[both]
    only_time = np.isfinite(time_series_vol) & ~np.isfinite(structural_vol)
    only_structural = ~np.isfinite(time_series_vol) & np.isfinite(structural_vol)
    blended[only_time] = time_series_vol[only_time]
    blended[only_structural] = structural_vol[only_structural]
    return blended


def _bayesian_shrink(volatility: np.ndarray, cap: np.ndarray, shrinkage_q: float) -> tuple[np.ndarray, np.ndarray]:
    """按市值分位把特异波动向组内市值加权均值收缩。原文式 (5.6) 到 (5.9)。

    收缩强度随预测值偏离组内均值的程度上升。q 很小（USE4 是 0.1），
    所以只有明显偏离所在市值组的股票会被明显拉回。组内标准差用等权、
    分母为 N-1，偏离则相对于市值加权均值计算。
    """
    shrunk = volatility.copy()
    intensity = np.zeros(volatility.shape, dtype=float)
    usable = np.isfinite(volatility) & np.isfinite(cap) & (cap > 0) & (volatility > 0)
    if usable.sum() < N_SIZE_DECILES:
        return shrunk, intensity
    order = np.flatnonzero(usable)[np.argsort(cap[usable], kind="mergesort")]
    groups = np.array_split(order, min(N_SIZE_DECILES, order.size))
    for group in groups:
        if group.size == 0:
            continue
        group_cap = cap[group]
        target = float(np.average(volatility[group], weights=group_cap))
        if group.size < 2:
            continue
        deviation = np.abs(volatility[group] - target)
        group_std = float(np.sqrt(np.sum((volatility[group] - target) ** 2) / (group.size - 1)))
        if group_std <= 1e-18:
            weight_on_prior = np.zeros(group.size)
        else:
            weight_on_prior = (shrinkage_q * deviation) / (group_std + shrinkage_q * deviation)
        shrunk[group] = weight_on_prior * target + (1.0 - weight_on_prior) * volatility[group]
        intensity[group] = weight_on_prior
    return shrunk, intensity


def _specific_volatility_multiplier(
    specific_return: np.ndarray,
    cap_panel: np.ndarray | None,
    cap_static: np.ndarray | None,
    estimation_universe: np.ndarray,
    specific_params: dict,
    notes: list[str],
) -> float:
    """特异波动率体制调整的乘数 λ_S，对应原文式 (5.10) 到 (5.12)。

    偏差统计使用当天开盘前的一日 EWMA 波动，不含 Newey-West，也不把期末才做完的
    贝叶斯收缩逐日重估进去。收缩主要改变截面上的相对高低，对市值加权的整体偏差
    方向影响较小；逐日重跑结构模型和分位收缩会把计算量提高一个样本量的倍数。

    原文的特异偏差是方差口径的市值加权平方标准化残差，所以乘数是该序列指数
    加权平均之后的平方根。因子偏差在进入平均之前已经开过一次平方根，两边最后
    都是波动率乘数，协方差或方差要乘乘数的平方。
    """
    one_day = _pit_volatility(specific_return, specific_params["vol_halflife"], VRA_MIN_OBS)
    bias = np.full(specific_return.shape[0], np.nan)
    for date in range(specific_return.shape[0]):
        cap = cap_static if cap_static is not None else cap_panel[date]
        current = specific_return[date]
        volatility = one_day[date]
        usable = (
            estimation_universe
            & np.isfinite(current)
            & np.isfinite(volatility)
            & (volatility > 0)
            & np.isfinite(cap)
            & (cap > 0)
        )
        if usable.sum() < VRA_MIN_NAMES:
            continue
        weights = cap[usable] / cap[usable].sum()
        bias[date] = np.sum(weights * (current[usable] / volatility[usable]) ** 2)
    smoothed = _ewma_of_finite(bias, specific_params["vra_halflife"])
    if not np.isfinite(smoothed) or smoothed <= 0:
        notes.append("特异波动率体制调整的有效样本不足，乘数按 1 处理。")
        return 1.0
    return float(np.sqrt(smoothed))


def industry_exposure_from_names(industry_names_panel, industry_names=None) -> tuple[np.ndarray, list[str]]:
    """把形状 (T, N) 的行业名称收成 (T, N, I) 的 0/1 暴露。

    每一天用当天自己的行业名称。缺失行业的股票该行全为 0。
    """
    names = np.asarray(industry_names_panel, dtype=object)
    if names.ndim != 2:
        raise ValueError("行业名称必须是形状 (T, N) 的数组。")
    if industry_names is None:
        labels = []
        seen = set()
        for value in names.reshape(-1):
            if value is None:
                continue
            text = str(value)
            if text in {"", "nan", "None", "<NA>"}:
                continue
            if text not in seen:
                seen.add(text)
                labels.append(text)
        industry_names = sorted(labels)
    else:
        industry_names = [str(x) for x in industry_names]
    if not industry_names:
        raise ValueError("没有可用的行业名称。")
    name_to_i = {name: i for i, name in enumerate(industry_names)}
    n_dates, n_names = names.shape
    exposure = np.zeros((n_dates, n_names, len(industry_names)), dtype=float)
    for t in range(n_dates):
        for j in range(n_names):
            value = names[t, j]
            if value is None:
                continue
            text = str(value)
            index = name_to_i.get(text)
            if index is not None:
                exposure[t, j, index] = 1.0
    return exposure, industry_names


def save_daily_risk_returns(path, factor_return, specific_return) -> None:
    """保存已经算好的日度因子收益和特质收益，供后续窗口直接复用。"""
    np.savez_compressed(
        path,
        factor_return=np.asarray(factor_return, dtype=float),
        specific_return=np.asarray(specific_return, dtype=float),
    )


def load_daily_risk_returns(path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as payload:
        return np.asarray(payload["factor_return"], dtype=float), np.asarray(payload["specific_return"], dtype=float)


def estimate_use4_volatility(
    returns,
    market_cap,
    industry_exposure,
    style_exposure,
    estimation_universe=None,
    industry_names=None,
    style_names=None,
    halted=None,
    total_return=None,
    risk_free=None,
    is_st=None,
    style_imputed=None,
    factor_return=None,
    specific_return=None,
    daily_returns_path=None,
) -> dict:
    """估计期末时点的因子协方差和特异波动。

    参数
    ----
    returns :
        形状 (T, N) 的日超额收益。NaN 表示当天没有收益。调用方应事先减去无风险利率。
    market_cap :
        形状 (N,) 或 (T, N) 的正市值。第 t 行是 t 日收盘市值。只给一列时，视为样本期内市值不变。
        第 t 日因子收益回归使用第 t-1 行市值。
    industry_exposure :
        形状 (N, I) 或 (T, N, I)。第 t 行是 t 日收盘的行业暴露，每只有效股票之和必须为 1。
        第 t 日因子收益回归使用第 t-1 行自己的行业，不用样本最后一天的行业。
        只传 (N, I) 时，视为样本期内行业分类不变。时变行业请传 (T, N, I)，
        或先用 industry_exposure_from_names 从每日行业名称生成。
        单行业股票传 0/1，多行业股票直接传分数暴露。
    style_exposure :
        已经标准化的 CNE5 风格暴露，形状 (N, 10) 或 (T, N, 10)。
        第 t 行是 t 日收盘暴露。第 t 日因子收益回归使用第 t-1 行。
        列顺序是 Beta、Momentum、Size、Earnings Yield、Residual Volatility、Growth、
        Book-to-Price、Leverage、Liquidity、Non-linear Size。由 build_cne5_style_exposures 生成。
    estimation_universe :
        形状 (N,) 的布尔数组。省略时全部股票都进入估计宇宙。
        因子收益回归只使用估计宇宙；宇宙外股票仍计算特异收益和风险预测。
    industry_names, style_names :
        行业名可以省略。风格名省略时使用 CNE5 的 10 个名称；传入时必须与该顺序一致。
    halted :
        形状 (T, N) 的停牌标记，True 表示当天停牌。停牌日和复牌第一天都不进入因子回归。
        停牌日的特质收益为缺失。复牌日的特质收益是整段累计残差除以区间天数的平方根。
        省略时视为没有停牌。
    total_return :
        形状 (T, N) 的日简单收益，用来计算复牌相对停牌前收盘的累计收益。
        省略时用 returns 连乘。停牌日可以是缺失，累计收益放在复牌日即可。
    risk_free :
        形状 (T,) 的日无风险收益。提供时从累计价格收益中减去同一区间的累计无风险收益，
        使复牌残差与超额收益口径的因子收益一致。
    is_st :
        形状 (T, N) 的 ST 标记，True 表示当天是 ST。这些股票不进入当天的因子收益回归，
        仍用当日因子收益计算特质收益。省略时视为没有 ST。
    style_imputed :
        形状 (T, N) 的布尔数组，True 表示该行至少有一个风格是用行业和对数市值补上的。
        第 t 日回归看第 t-1 行的这个标记。这些股票不进入因子收益回归，仍计算特质收益。
        由 build_cne5_style_exposures 生成。
    factor_return, specific_return :
        已经算好的日度因子收益和特质收益，形状分别是 (T, K) 和 (T, N)。
        两者一起传入时，跳过逐日截面回归和复牌特质收益回填，直接估计协方差。
        传入的特质收益应已经包含复牌日处理。
    daily_returns_path :
        日度收益缓存文件。文件存在且形状匹配时直接读取；否则算完后写入。

    返回
    ----
    dict
        factor_exposure 的列顺序是国家、行业、风格，对应样本最后一天收盘。
        factor_covariance、specific_volatility 和 specific_variance 都是日频，
        样本截至最后一天收盘。持仓期缩放在优化器里做。
        因子协方差对应期末收盘暴露，不要和历史某一天的暴露混用。

        每个交易日的行业因子收益都满足市值加权和为 0。行业市值权重在样本期内
        几乎不变时，因子协方差在这个约束方向上会接近奇异。这是约束回归的结果：
        该方向本身不是一个可实现的因子组合。
    """
    params = _validate_parameters()
    factor_params = params["factor"]
    specific_params = params["specific"]
    notes: list[str] = []

    asset_return = _as_float(returns, "收益")
    if asset_return.ndim != 2:
        raise ValueError("收益必须是形状 (T, N) 的二维数组。")
    n_dates, n_names = asset_return.shape
    asset_return = asset_return.copy()
    asset_return[~np.isfinite(asset_return)] = np.nan

    cap_values = _as_float(market_cap, "市值")
    cap_static = None
    cap_panel = None
    if cap_values.ndim == 1:
        if cap_values.shape != (n_names,):
            raise ValueError("一维市值的长度必须等于股票数。")
        cap_static = cap_values
    elif cap_values.ndim == 2:
        if cap_values.shape != (n_dates, n_names):
            raise ValueError("二维市值的形状必须是 (T, N)。")
        cap_panel = cap_values
    else:
        raise ValueError("市值只能是形状 (N,) 或 (T, N) 的数组。")

    industry_values = _as_float(industry_exposure, "行业暴露")
    industry_static = None
    industry_panel = None
    if industry_values.ndim == 2:
        if industry_values.shape[0] != n_names:
            raise ValueError("二维行业暴露的行数必须等于股票数。")
        industry_static = industry_values
        n_industry = industry_values.shape[1]
    elif industry_values.ndim == 3:
        if industry_values.shape[0] != n_dates or industry_values.shape[1] != n_names:
            raise ValueError("三维行业暴露的形状必须是 (T, N, I)。")
        industry_panel = industry_values
        n_industry = industry_values.shape[2]
    else:
        raise ValueError("行业暴露只能是形状 (N, I) 或 (T, N, I) 的数组。")
    if n_industry < 1:
        raise ValueError("至少需要一个行业因子。")
    if industry_static is not None and n_dates > 1:
        notes.append("行业暴露是 (N, I)，各日回归共用这一张行业表。时变行业应传入 (T, N, I)。")

    if estimation_universe is None:
        universe = np.ones(n_names, dtype=bool)
    else:
        universe = np.asarray(estimation_universe, dtype=bool)
        if universe.shape != (n_names,):
            raise ValueError("估计宇宙掩码的形状必须是 (N,)。")
    if not universe.any():
        raise ValueError("估计宇宙里没有任何股票。")

    styles_in = _as_float(style_exposure, "风格暴露")
    style_static = None
    style_panel = None
    n_style = len(CNE5_STYLE_NAMES)
    if styles_in.ndim == 2 and styles_in.shape == (n_names, n_style):
        style_static = styles_in
    elif styles_in.ndim == 3 and styles_in.shape == (n_dates, n_names, n_style):
        style_panel = styles_in
    else:
        raise ValueError(
            f"风格暴露的形状必须是 (N, {n_style}) 或 (T, N, {n_style})，"
            "列顺序为 CNE5 的 10 个风格。请先调用 build_cne5_style_exposures。"
        )
    if style_names is None:
        style_names = list(CNE5_STYLE_NAMES)
    elif list(style_names) != list(CNE5_STYLE_NAMES):
        raise ValueError("风格名称和顺序固定为 CNE5 的 10 个风格。")

    if halted is None:
        halt_mask = np.zeros((n_dates, n_names), dtype=bool)
    else:
        halt_mask = np.asarray(halted, dtype=bool)
        if halt_mask.shape != (n_dates, n_names):
            raise ValueError("停牌标记的形状必须是 (T, N)。")
    if is_st is None:
        st_mask = np.zeros((n_dates, n_names), dtype=bool)
    else:
        st_mask = np.asarray(is_st, dtype=bool)
        if st_mask.shape != (n_dates, n_names):
            raise ValueError("ST 标记的形状必须是 (T, N)。")
    if style_imputed is None:
        imputed_mask = np.zeros((n_dates, n_names), dtype=bool)
    else:
        imputed_mask = np.asarray(style_imputed, dtype=bool)
        if imputed_mask.shape != (n_dates, n_names):
            raise ValueError("风格补全标记的形状必须是 (T, N)。")
    if total_return is None:
        price_return = asset_return
    else:
        price_return = _as_float(total_return, "简单收益")
        if price_return.shape != (n_dates, n_names):
            raise ValueError("简单收益的形状必须是 (T, N)。")
        price_return = price_return.copy()
        price_return[~np.isfinite(price_return)] = np.nan
    if risk_free is None:
        risk_free_series = None
    else:
        risk_free_series = _as_float(risk_free, "无风险收益").reshape(-1)
        if risk_free_series.shape != (n_dates,):
            raise ValueError("无风险收益的长度必须等于交易日数。")

    if industry_names is None:
        industry_names = [f"industry_{i + 1}" for i in range(n_industry)]
    elif len(industry_names) != n_industry:
        raise ValueError("行业名称数量与行业暴露列数不一致。")
    factor_names = ["country", *list(industry_names), *list(style_names)]

    def _cap_on(date: int) -> np.ndarray:
        return cap_static if cap_static is not None else cap_panel[date]

    def _industry_on(date: int) -> np.ndarray:
        return industry_static if industry_static is not None else industry_panel[date]

    def _check_industry(industry: np.ndarray) -> None:
        # 行业暴露同时服务于回归和国家因子约束，不允许缺行，也不允许出现空行业。
        if not np.all(np.isfinite(industry)):
            raise ValueError("行业暴露含有缺失值或无穷值。")
        deviation = np.abs(industry.sum(axis=1) - 1.0)
        if np.any(deviation > INDUSTRY_SUM_TOL):
            count = int(np.sum(deviation > INDUSTRY_SUM_TOL))
            raise ValueError(f"有 {count} 只股票的行业暴露之和不为 1。")
        empty = np.all(np.abs(industry) <= 1e-12, axis=0)
        if np.any(empty):
            raise ValueError("存在在全部股票上都是 0 的行业，请从行业暴露中删掉该列。")

    n_factors = 1 + n_industry + n_style
    reused_daily_returns = False
    failed_exposure_days = 0
    if factor_return is None and specific_return is None and daily_returns_path is not None:
        cache_path = str(daily_returns_path)
        try:
            loaded_factor, loaded_specific = load_daily_risk_returns(cache_path)
        except (FileNotFoundError, OSError, KeyError, ValueError):
            loaded_factor, loaded_specific = None, None
        if (
            loaded_factor is not None
            and loaded_factor.shape == (n_dates, n_factors)
            and loaded_specific.shape == (n_dates, n_names)
        ):
            factor_return = loaded_factor
            specific_return = loaded_specific
            notes.append(f"已读取日度因子收益和特质收益缓存 {cache_path}。")
    if factor_return is not None or specific_return is not None:
        if factor_return is None or specific_return is None:
            raise ValueError("复用日度收益时，因子收益和特质收益要一起传入。")
        factor_return = _as_float(factor_return, "因子收益")
        specific_return = _as_float(specific_return, "特质收益")
        if factor_return.shape != (n_dates, n_factors):
            raise ValueError("因子收益的形状必须是 (T, K)，K 为国家、行业和风格因子数之和。")
        if specific_return.shape != (n_dates, n_names):
            raise ValueError("特质收益的形状必须是 (T, N)。")
        reused_daily_returns = True
        notes.append("使用已经算好的日度因子收益和特质收益，不再重复截面回归。")
        for date in range(n_dates):
            _check_industry(_industry_on(date))
    else:
        _log(f"开始估计因子收益，样本 {n_dates} 天、{n_names} 只股票。")
        factor_return = np.full((n_dates, n_factors), np.nan)
        specific_return = np.full((n_dates, n_names), np.nan)
        for date in range(n_dates):
            _check_industry(_industry_on(date))
            styles_today = style_static if style_static is not None else style_panel[date]
            # 描述子窗口还没覆盖到的日期，风格暴露整行为缺失。
            if not np.any(np.all(np.isfinite(styles_today), axis=1)):
                failed_exposure_days += 1
            # 第 0 日没有前一日收盘暴露，这一天不做因子收益回归。
            if date == 0 and style_panel is not None:
                continue
            # 第 t 日收益对第 t-1 日收盘暴露回归。静态暴露没有更早的一行，各日共用。
            # 行业暴露若是 (T, N, I)，这里用的是第 t-1 日自己的行业。
            exposure_date = date if style_static is not None else date - 1
            prior = date - 1 if date > 0 else 0
            cap_exposure = _cap_on(prior if cap_panel is not None else date)
            industry_exposure_row = _industry_on(prior if industry_panel is not None else date)
            styles = style_static if style_static is not None else style_panel[exposure_date]
            if not np.any(np.all(np.isfinite(styles), axis=1)):
                continue
            # 停牌日，以及停牌结束后的第一个交易日，都不参与当天的因子收益回归。
            resume_today = halt_mask[date - 1] & ~halt_mask[date] if date > 0 else np.zeros(n_names, dtype=bool)
            exclude = halt_mask[date] | resume_today
            # ST 看当天。风格补全看回归所用的那一行暴露。特异收益仍用当日因子收益计算。
            imputed_row = imputed_mask[date] if style_static is not None else imputed_mask[exposure_date]
            leave_regression = st_mask[date] | imputed_row
            daily_factor, daily_specific, _exposures = _regression_day(
                asset_return[date],
                cap_exposure,
                industry_exposure_row,
                styles,
                universe,
                exclude,
                leave_regression,
            )
            factor_return[date] = daily_factor
            specific_return[date] = daily_specific

    last_industry = _industry_on(n_dates - 1)
    last_styles = style_static if style_static is not None else style_panel[-1]
    last_cap = _cap_on(n_dates - 1)
    last_exposures = np.column_stack([
        np.ones(n_names),
        last_industry,
        last_styles,
    ])
    if not np.any(np.all(np.isfinite(last_styles), axis=1)):
        raise ValueError(
            "样本最后一天的风格暴露无法形成。请检查描述子窗口是否已经覆盖到期末，"
            "以及财务描述子在期末是否大面积缺失。"
        )
    if not np.any(np.all(np.isfinite(factor_return), axis=1)):
        raise ValueError("整个样本都没有做出因子收益回归。请检查缺失值、市值和估计宇宙。")
    if failed_exposure_days:
        notes.append(
            f"有 {failed_exposure_days} 天的风格暴露还没有截面差异，这些天不进入协方差。"
        )
    if np.any(halt_mask) and not reused_daily_returns:
        filled, missing = _assign_resume_specific(
            specific_return,
            factor_return,
            price_return,
            risk_free_series,
            halt_mask,
            industry_static,
            industry_panel,
            style_static,
            style_panel,
        )
        notes.append(
            f"复牌日写入 {filled} 个缩放后的特质收益；"
            f"另有 {missing} 个复牌日因累计收益或停牌前暴露无效而保持缺失。"
        )
    if np.any(st_mask):
        notes.append("当天为 ST 的股票不进入因子收益回归，仍用当日因子收益计算特质收益。")
    if np.any(imputed_mask):
        notes.append("仍有风格由行业和对数市值补全的股票不进入因子收益回归，仍计算特质收益。")

    partial_missing = np.isfinite(factor_return).any(axis=1) & ~np.isfinite(factor_return).all(axis=1)
    if partial_missing.any():
        _log("因子收益存在部分缺失，使用 EM 算法填补。")
        factor_return = _em_impute_factor_returns(factor_return, factor_params["corr_halflife"])
        notes.append(f"有 {int(partial_missing.sum())} 天的因子收益只缺失一部分，已用 EM 算法填补。")

    _log("估计因子协方差。")
    base_covariance, effective_n = _factor_covariance_base(factor_return, factor_params, notes)
    eigen_covariance, eigen_bias = _eigenfactor_adjust(base_covariance, effective_n, notes)
    factor_multiplier = _factor_volatility_multiplier(factor_return, factor_params, notes)
    factor_covariance = (factor_multiplier ** 2) * eigen_covariance

    _log("估计特异风险。")
    stats = _specific_time_series(specific_return, specific_params)
    gamma = _specific_gamma(stats)
    time_series_vol = stats["volatility"].copy()
    # 没有观测或方差被估成 0 时，不把 0 波动交给优化器当无风险对冲。
    time_series_vol[(stats["n_obs"] < 1) | (stats["variance"] <= 0)] = np.nan
    structural, structural_scale = _structural_volatility(
        time_series_vol,
        gamma,
        last_industry,
        last_styles,
        last_cap,
        universe,
        notes,
    )
    blended = _blend(time_series_vol, structural, gamma)
    shrunk, shrinkage_intensity = _bayesian_shrink(blended, last_cap, specific_params["shrinkage_q"])
    missing_specific = ~np.isfinite(shrunk) | (shrunk <= 0)
    if missing_specific.all():
        raise ValueError("所有股票的特异波动都无法估计。")
    if missing_specific.any():
        shrunk[missing_specific] = np.nanmedian(shrunk[~missing_specific])
        notes.append(f"有 {int(missing_specific.sum())} 只股票的特异波动无法估计，已用截面中位数填补。")
    specific_multiplier = _specific_volatility_multiplier(
        specific_return,
        cap_panel,
        cap_static,
        universe,
        specific_params,
        notes,
    )
    specific_volatility = specific_multiplier * shrunk
    specific_variance = specific_volatility ** 2

    style_slice = last_exposures[:, 1 + n_industry :]
    style_cap_mean = []
    style_equal_std = []
    style_mask = universe & np.isfinite(last_cap) & (last_cap > 0)
    for column in range(n_style):
        values = style_slice[:, column]
        usable = style_mask & np.isfinite(values)
        style_cap_mean.append(float(np.average(values[usable], weights=last_cap[usable])))
        style_equal_std.append(float(np.sqrt(np.mean((values[usable] - style_cap_mean[-1]) ** 2))))

    residual_beta_correlation = _weighted_correlation(
        last_styles[:, CNE5_RESVOL_INDEX],
        last_styles[:, CNE5_BETA_INDEX],
        last_cap,
        style_mask,
    )
    non_linear_size_correlation = _weighted_correlation(
        last_styles[:, -1],
        last_styles[:, CNE5_SIZE_INDEX],
        last_cap,
        style_mask,
    )

    constraint_gap = []
    industry_columns = slice(1, 1 + n_industry)
    for date in range(n_dates):
        current = factor_return[date]
        if not np.all(np.isfinite(current)):
            continue
        cap_today = _cap_on(date)
        industry_today = _industry_on(date)
        usable = universe & np.all(np.isfinite(industry_today), axis=1) & np.isfinite(cap_today) & (cap_today > 0)
        industry_weight = cap_today[usable] @ industry_today[usable]
        industry_weight = industry_weight / industry_weight.sum()
        constraint_gap.append(abs(float(industry_weight @ current[industry_columns])))

    if daily_returns_path is not None and not reused_daily_returns:
        save_daily_risk_returns(daily_returns_path, factor_return, specific_return)
        notes.append(f"已保存日度因子收益和特质收益到 {daily_returns_path}。")

    _log("波动估计完成。")
    return {
        "factor_names": factor_names,
        "factor_exposure": last_exposures,
        "factor_covariance": factor_covariance,
        "specific_volatility": specific_volatility,
        "specific_variance": specific_variance,
        "industry_exposure": last_industry,
        "factor_return": factor_return,
        "specific_return": specific_return,
        "diagnostics": {
            "model_variant": MODEL_VARIANT,
            "style_factors": list(CNE5_STYLE_NAMES),
            "skipped_exposure_days": failed_exposure_days,
            "residual_volatility_beta_correlation": residual_beta_correlation,
            "non_linear_size_size_correlation": non_linear_size_correlation,
            "n_valid_factor_days": int(np.all(np.isfinite(factor_return), axis=1).sum()),
            "effective_sample_size_correlation": effective_n,
            "factor_volatility_multiplier": factor_multiplier,
            "specific_volatility_multiplier": specific_multiplier,
            "eigenfactor_volatility_bias": eigen_bias,
            "gamma": gamma,
            "shrinkage_intensity": shrinkage_intensity,
            "structural_scale_E0": float(structural_scale),
            "specific_nw_multiplier": stats["nw_multiplier"],
            "style_cap_weighted_mean": np.array(style_cap_mean),
            "style_equal_weighted_std": np.array(style_equal_std),
            "max_industry_constraint_gap": float(np.max(constraint_gap) if constraint_gap else np.nan),
            "notes": notes,
        },
    }
