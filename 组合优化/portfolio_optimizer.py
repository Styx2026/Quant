# -*- coding: utf-8 -*-
"""均值-方差组合优化。

风险使用因子模型，不展开成股票之间的完整协方差。给 A 股使用时，因子暴露
按 CNE5 排列为国家、行业和 10 个风格。换手以交易成本进入目标函数，是软惩罚。
行业主动权重和个股主动权重是硬约束，不可行时直接报错，不自动放宽。
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

try:
    import clarabel
except ImportError as exc:  # pragma: no cover
    raise ImportError("组合优化需要 clarabel。请先执行：pip install clarabel") from exc

# =============================================================================
# 参数
# 改优化行为只改这一段。优化函数在每次调用时读取这里的当前值。
# 因子得分、IC、协方差、特异方差和交易成本必须使用同一个预测期。波动估计默认给出月度口径。
# =============================================================================

# 风险厌恶系数 λ。目标函数里跟踪误差方差前面的系数是 λ/2，
# 因此组合主动权重的边际风险惩罚正好是 λ Σ h。λ 越大，越不愿意偏离基准。
RISK_AVERSION = 1.0

# 换手惩罚的强度。实际扣减的是 TURNOVER_PENALTY * sum(c_i * |Δw_i|)。
# 设为 1 时，c_i 就是目标函数里的真实单位成本。
TURNOVER_PENALTY = 1.0

# 没有另行传入个股成本时，所有股票使用这一单边费率。
# 费用记在 |Δw| 上，买入和卖出都计。单边 10bp、把 10% 的权重从一只股票换到另一只，
# 总成本是 0.001 * 0.20 = 2bp。
DEFAULT_TRADE_COST = 0.001

# 个股相对基准权重的绝对偏离上限。传入向量时以向量为准。
STOCK_DEVIATION_LIMIT = 0.01

# 行业权重相对基准行业权重的绝对偏离上限。传入向量时以向量为准。
INDUSTRY_DEVIATION_LIMIT = 0.02

# True 时权重不能为负。下限会和个股偏离下限取较严的一个。
LONG_ONLY = True

# True 时要求权重之和等于 1。
FULLY_INVESTED = True

# 求解器精度和迭代上限。权重和约束违约超过下面的容忍度就视为没有真正解出。
SOLVER_MAX_ITER = 500
SOLVER_TOL = 1e-8
SOLUTION_TOL = 1e-6


def _as_float(array, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} 必须是有限数值，不能为空，也不能含 NaN 或无穷大。")
    return values


def _limit(value, length: int, default: float, name: str) -> np.ndarray:
    """把标量或向量偏离上限变成长度为 length 的非负数组。省略时用参数区的默认值。"""
    if value is None:
        value = default
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        if not np.isfinite(array) or array < 0:
            raise ValueError(f"{name} 必须是非负有限数值。")
        return np.full(length, float(array))
    if array.shape != (length,) or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} 必须是非负标量，或长度为 {length} 的非负向量。")
    return array


def _trade_cost(value, n_names: int) -> np.ndarray:
    if value is None:
        value = DEFAULT_TRADE_COST
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        if not np.isfinite(array) or array < 0:
            raise ValueError("交易成本必须是非负有限数值。")
        return np.full(n_names, float(array))
    if array.shape != (n_names,) or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"交易成本必须是非负标量，或长度为 {n_names} 的非负向量。")
    return array


def _validate_settings() -> None:
    if RISK_AVERSION <= 0 or not np.isfinite(RISK_AVERSION):
        raise ValueError("RISK_AVERSION 必须是正数。均值-方差目标需要正的风险厌恶。")
    if TURNOVER_PENALTY < 0 or not np.isfinite(TURNOVER_PENALTY):
        raise ValueError("TURNOVER_PENALTY 必须是非负有限数值。")
    if SOLVER_MAX_ITER < 1 or SOLVER_TOL <= 0:
        raise ValueError("求解器迭代次数和精度设置无效。")


def _symmetrize_covariance(covariance: np.ndarray) -> np.ndarray:
    """接受微小的数值不对称和负特征值；明显不是协方差就报错。"""
    sym = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(sym)
    if values[0] < -1e-8:
        raise ValueError("因子协方差有明显的负特征值，不能作为风险矩阵。")
    if values[0] < 0:
        values = np.clip(values, 0.0, None)
        sym = (vectors * values) @ vectors.T
        sym = 0.5 * (sym + sym.T)
    return sym


def _information_coefficient(value, n_names: int) -> np.ndarray:
    """IC 可以是全体股票共用的标量，也可以是逐股的 (N,) 向量。"""
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        if not np.isfinite(float(array)):
            raise ValueError("IC 必须是有限数值。")
        return np.full(n_names, float(array))
    if array.shape != (n_names,) or not np.all(np.isfinite(array)):
        raise ValueError(f"IC 必须是有限标量，或长度为 {n_names} 的有限向量。")
    return array


def optimize_portfolio(
    factor_alpha,
    information_coefficient,
    factor_exposure,
    factor_covariance,
    specific_variance,
    industry_exposure,
    benchmark_weight,
    benchmark_industry_weight,
    previous_weight,
    trade_cost=None,
    stock_deviation=None,
    industry_deviation=None,
) -> dict:
    """求解带换手惩罚和硬偏离约束的主动均值-方差组合。

    最小化

        (λ / 2) * (w - w_b)' Σ (w - w_b) - α' w + κ * sum_i c_i |w_i - w_prev_i|

    其中 Σ = X F X' + diag(特异方差)，但不形成 N×N 矩阵。因子暴露的主动部分
    用辅助变量 y = X' w 表示，二次项只落在 y 和特异方差的对角线上。

    送进来的是因子得分 s 和 IC，不是已经换算好的预期收益。个股预期收益在这里合成：

        α_i = IC_i × σ_i × s_i

    σ_i 是特异方差的平方根，已经和因子协方差处于同一个预测期。s_i 按截面标准化后的
    得分使用，截面标准差为 1 时，IC 就是得分和随后收益的相关系数。

    基准固定时，α' w 和 α' (w - w_b) 只差一个常数，最优权重相同。风险惩罚的是
    相对基准的主动方差，也就是跟踪误差的平方，不是组合的绝对波动。

    参数
    ----
    factor_alpha :
        形状 (N,) 的因子得分。截面标准化后使用，标准差应为 1。
    information_coefficient :
        IC。标量时所有股票共用；形状 (N,) 时按股票给出。
    factor_exposure :
        形状 (N, K)，通常就是波动估计返回的 factor_exposure。
    factor_covariance :
        形状 (K, K)，通常就是波动估计返回的 factor_covariance。
    specific_variance :
        形状 (N,) 的特异方差，不是标准差。
    industry_exposure :
        形状 (N, I)，每行之和为 1。
    benchmark_weight :
        形状 (N,) 的基准个股权重，和为 1。
    benchmark_industry_weight :
        形状 (I,) 的基准行业权重，和为 1。行业硬约束以这组权重为中心，
        不会在优化器内部用个股权重重新汇总。
    previous_weight :
        形状 (N,) 的已有持仓。没有旧持仓、又希望惩罚相对基准的交易时，传入基准权重。
    trade_cost, stock_deviation, industry_deviation :
        省略时使用参数区的标量。也可以按股票或按行业传入向量。

    返回
    ----
    dict
        weight 是最优权重。utility 是 α'w 减去风险惩罚和换手成本，越大越好。
        这里的 α 是 IC × 特异波动 × 因子得分。求解失败或硬约束互相冲突时抛出异常。
    """
    _validate_settings()
    score = _as_float(factor_alpha, "因子得分")
    exposure = _as_float(factor_exposure, "因子暴露")
    covariance = _as_float(factor_covariance, "因子协方差")
    specific = _as_float(specific_variance, "特异方差")
    industry = _as_float(industry_exposure, "行业暴露")
    benchmark = _as_float(benchmark_weight, "基准个股权重")
    benchmark_industry = _as_float(benchmark_industry_weight, "基准行业权重")
    previous = _as_float(previous_weight, "已有持仓")

    if score.ndim != 1:
        raise ValueError("因子得分必须是一维数组。")
    n_names = score.shape[0]
    ic = _information_coefficient(information_coefficient, n_names)
    if exposure.ndim != 2 or exposure.shape[0] != n_names:
        raise ValueError("因子暴露的形状必须是 (N, K)，且行数等于股票数。")
    n_factors = exposure.shape[1]
    if n_factors < 1 or covariance.shape != (n_factors, n_factors):
        raise ValueError("因子协方差必须是与因子暴露列数一致的方阵。")
    if specific.shape != (n_names,) or np.any(specific < 0):
        raise ValueError("特异方差必须是长度为 N 的非负数组。")
    if industry.ndim != 2 or industry.shape[0] != n_names:
        raise ValueError("行业暴露的形状必须是 (N, I)。")
    n_industry = industry.shape[1]
    if benchmark.shape != (n_names,) or previous.shape != (n_names,):
        raise ValueError("基准个股权重和已有持仓的长度都必须等于股票数。")
    if benchmark_industry.shape != (n_industry,):
        raise ValueError("基准行业权重的长度必须等于行业数。")
    if abs(benchmark.sum() - 1.0) > 1e-6:
        raise ValueError(f"基准个股权重之和必须为 1，当前是 {benchmark.sum():.6f}。")
    if abs(benchmark_industry.sum() - 1.0) > 1e-6:
        raise ValueError(f"基准行业权重之和必须为 1，当前是 {benchmark_industry.sum():.6f}。")
    industry_gap = np.abs(industry.sum(axis=1) - 1.0)
    if np.any(industry_gap > 1e-6):
        raise ValueError("每只股票的行业暴露之和必须为 1。")

    covariance = _symmetrize_covariance(covariance)
    expected = ic * np.sqrt(specific) * score
    cost = _trade_cost(trade_cost, n_names)
    stock_limit = _limit(stock_deviation, n_names, STOCK_DEVIATION_LIMIT, "个股偏离上限")
    industry_limit = _limit(industry_deviation, n_industry, INDUSTRY_DEVIATION_LIMIT, "行业偏离上限")

    lower = benchmark - stock_limit
    upper = benchmark + stock_limit
    if LONG_ONLY:
        lower = np.maximum(lower, 0.0)
    if np.any(lower > upper + 1e-10):
        raise ValueError("个股权重下限高于上限。常见原因是基准权重为负，同时又禁止做空。")
    if FULLY_INVESTED and lower.sum() > 1.0 + 1e-8:
        raise ValueError(
            f"个股下限之和为 {lower.sum():.4f}，已经大于 1，满仓约束无解。"
            "需要放宽个股偏离上限，或允许做空。"
        )
    if FULLY_INVESTED and upper.sum() < 1.0 - 1e-8:
        raise ValueError(
            f"个股上限之和为 {upper.sum():.4f}，小于 1，满仓约束无解。需要放宽个股偏离上限。"
        )

    industry_lower = benchmark_industry - industry_limit
    industry_upper = benchmark_industry + industry_limit
    if np.any(industry_lower > industry_upper + 1e-10):
        raise ValueError("行业权重下限高于上限。")

    # 变量顺序：[持仓 w, 换手辅助变量 t, 因子暴露 y]。t >= |w - w_prev|，y = X' w。
    n_variables = n_names + n_names + n_factors
    eye = sp.eye(n_names, format="csc")
    zeros_nn = sp.csc_matrix((n_names, n_names))
    zeros_nk = sp.csc_matrix((n_names, n_factors))
    zeros_kn = sp.csc_matrix((n_factors, n_names))
    exposure_matrix = sp.csc_matrix(exposure)
    industry_matrix = sp.csc_matrix(industry)

    def _row(*blocks):
        return sp.hstack(blocks, format="csc")

    equalities = []
    equality_rhs = []
    if FULLY_INVESTED:
        ones = sp.csc_matrix(np.ones((1, n_names)))
        equalities.append(_row(ones, sp.csc_matrix((1, n_names)), sp.csc_matrix((1, n_factors))))
        equality_rhs.append(np.array([1.0]))
    equalities.append(_row(-exposure_matrix.T, zeros_kn, sp.eye(n_factors, format="csc")))
    equality_rhs.append(np.zeros(n_factors))

    inequalities = [
        _row(eye, -eye, zeros_nk),   # w - t <= w_prev
        _row(-eye, -eye, zeros_nk),  # -w - t <= -w_prev
        _row(eye, zeros_nn, zeros_nk),
        _row(-eye, zeros_nn, zeros_nk),
        _row(industry_matrix.T, sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_factors))),
        _row(-industry_matrix.T, sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_factors))),
    ]
    inequality_rhs = np.concatenate(
        [
            previous,
            -previous,
            upper,
            -lower,
            industry_upper,
            -industry_lower,
        ]
    )

    constraint_matrix = sp.vstack([*equalities, *inequalities], format="csc")
    constraint_rhs = np.concatenate([*equality_rhs, inequality_rhs])
    n_equality = sum(block.shape[0] for block in equalities)

    # clarabel 的目标是 1/2 x' P x + q' x。把 (λ/2) h' D h 展开后，P 的持仓对角是 λD。
    specific_quadratic = sp.diags(RISK_AVERSION * specific, format="csc")
    factor_quadratic = sp.csc_matrix(RISK_AVERSION * covariance)
    quadratic = sp.block_diag(
        (specific_quadratic, sp.csc_matrix((n_names, n_names)), factor_quadratic),
        format="csc",
    )
    quadratic = sp.triu(quadratic).tocsc()

    benchmark_factor = exposure.T @ benchmark
    linear = np.concatenate(
        [
            -RISK_AVERSION * specific * benchmark - expected,
            TURNOVER_PENALTY * cost,
            -RISK_AVERSION * (covariance @ benchmark_factor),
        ]
    )
    if linear.shape[0] != n_variables:
        raise RuntimeError("优化变量维度不一致。")

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(SOLVER_MAX_ITER)
    settings.tol_feas = float(SOLVER_TOL)
    settings.tol_gap_abs = float(SOLVER_TOL)
    settings.tol_gap_rel = float(SOLVER_TOL)
    cones = [clarabel.ZeroConeT(n_equality), clarabel.NonnegativeConeT(constraint_matrix.shape[0] - n_equality)]
    solver = clarabel.DefaultSolver(quadratic, linear, constraint_matrix, constraint_rhs, cones, settings)
    solution = solver.solve()
    status = str(solution.status)
    if "Solved" not in status:
        raise RuntimeError(
            f"优化失败，求解器状态为 {status}。"
            "若状态是不可行，说明满仓、禁止做空、个股偏离和行业偏离没有公共解；"
            "代码不会自动放宽硬约束。"
        )

    weight = np.asarray(solution.x[:n_names], dtype=float).copy()
    turnover_variable = np.asarray(solution.x[n_names : 2 * n_names], dtype=float)
    factor_variable = np.asarray(solution.x[2 * n_names :], dtype=float)
    if LONG_ONLY:
        weight[np.abs(weight) <= SOLUTION_TOL] = 0.0
        weight = np.maximum(weight, 0.0)

    factor_link_gap = np.max(np.abs(exposure.T @ weight - factor_variable))
    budget_gap = abs(float(weight.sum() - 1.0)) if FULLY_INVESTED else 0.0
    stock_violation = max(
        float(np.max(lower - weight)),
        float(np.max(weight - upper)),
        0.0,
    )
    industry_weight = industry.T @ weight
    industry_violation = max(
        float(np.max(industry_lower - industry_weight)),
        float(np.max(industry_weight - industry_upper)),
        0.0,
    )
    turnover_gap = float(np.max(np.abs(weight - previous) - turnover_variable))
    worst_violation = max(factor_link_gap, budget_gap, stock_violation, industry_violation, turnover_gap)
    if worst_violation > 1e-4:
        raise RuntimeError(f"求解器报告成功，但最大约束违约达到 {worst_violation:.3e}，结果未采用。")

    active = weight - benchmark
    active_factor = exposure.T @ active
    factor_variance = float(active_factor @ covariance @ active_factor)
    specific_variance_portfolio = float(np.sum(specific * active ** 2))
    active_variance = factor_variance + specific_variance_portfolio
    traded = np.abs(weight - previous)
    transaction_cost = float(TURNOVER_PENALTY * np.sum(cost * traded))
    portfolio_expected = float(expected @ weight)
    utility = portfolio_expected - 0.5 * RISK_AVERSION * active_variance - transaction_cost

    return {
        "weight": weight,
        "active_weight": active,
        "industry_weight": industry_weight,
        "industry_active_weight": industry_weight - benchmark_industry,
        "expected_return": portfolio_expected,
        "benchmark_expected_return": float(expected @ benchmark),
        "active_expected_return": float(expected @ active),
        "active_factor_variance": factor_variance,
        "active_specific_variance": specific_variance_portfolio,
        "active_variance": active_variance,
        "tracking_error": float(np.sqrt(max(active_variance, 0.0))),
        "turnover_one_way": float(0.5 * traded.sum()),
        "turnover_two_way": float(traded.sum()),
        "transaction_cost": transaction_cost,
        "utility": utility,
        "solver_status": status,
        "max_constraint_violation": worst_violation,
        "n_stock_at_lower": int(np.sum(weight <= lower + 1e-6)),
        "n_stock_at_upper": int(np.sum(weight >= upper - 1e-6)),
        "n_industry_at_bound": int(
            np.sum(np.abs(np.abs(industry_weight - benchmark_industry) - industry_limit) <= 1e-6)
        ),
    }
