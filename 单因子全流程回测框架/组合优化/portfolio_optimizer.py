# -*- coding: utf-8 -*-
"""组合优化。

目标是预期收益减去换手成本。事前跟踪误差、行业主动权重、个股主动权重、
成分股权重下限和基准成分股占比都是硬约束，不可行时直接报错，不自动放宽。风险使用因子模型，不展开成股票之间的
完整协方差。给 A 股使用时，因子暴露按 CNE5 排列为国家、行业和 10 个风格。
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
# 波动估计传入的是日频协方差和日频特异方差。优化器按持仓期放大：
# 因子协方差和特异方差乘 HORIZON_DAYS，特异波动乘 sqrt(HORIZON_DAYS)。
# 因子得分、IC 和交易成本要和这个持仓期一致。信号若是日度，把这里改成 1。
# =============================================================================

# 持仓期长度，单位是交易日。一个月约 21 个交易日。
HORIZON_DAYS = 21

# 年化事前跟踪误差上限。一年按 252 个交易日。
# 约束用的是持仓期口径：持仓期上限 = 年化上限 × sqrt(HORIZON_DAYS / 252)。
# 默认 0.06 在 21 天持仓期上约为 1.73%。
TRADING_DAYS_PER_YEAR = 252
TRACKING_ERROR_LIMIT = 0.06

# 沪深 A 股手续费。主板、创业板、科创板这几项相同。
# 券商佣金取常见的万 2.5，其中已经包含经手费 0.00341% 和证管费 0.002%。
# 过户费 0.001% 按沪市在佣金外单列。深市过户费通常含在佣金报价里，同样报万 2.5 时买入少 0.1bp。
# 印花税只在卖出收取，费率是法定 0.1% 减半后的 0.05%。
# 每笔佣金不足 5 元按 5 元。优化器按权重计费，不按委托笔数收这 5 元。
BROKER_COMMISSION = 0.00025
TRANSFER_FEE = 0.00001
STAMP_TAX = 0.0005
BUY_COMMISSION = BROKER_COMMISSION + TRANSFER_FEE
SELL_COMMISSION = BUY_COMMISSION + STAMP_TAX

# 滑点，也是买卖双边的固定比例。单边 5bp。
SLIPPAGE = 0.0005

# 组合总资产，和平均成交额用同一货币单位。先按 1 亿元。
TOTAL_ASSET = 100_000_000.0

# 冲击成本比例上限。费用按 min(公式比例, 2 个百分点) 计算，超过 2% 的成交仍然允许。
IMPACT_COST_LIMIT = 0.02

# 个股相对基准权重的绝对偏离上限。传入向量时以向量为准。
STOCK_DEVIATION_LIMIT = 0.02

# 成分股权重下限。成分股是基准权重大于 0 的股票。
# 这些股票的持仓权重不得低于这个数，并与个股偏离下限、禁止做空取更严的一个。
# 默认 0，不额外抬高下限。传入向量时按股票分别给下限。
CONSTITUENT_WEIGHT_FLOOR = 0.0

# 行业权重相对基准行业权重的绝对偏离上限。传入向量时以向量为准。
INDUSTRY_DEVIATION_LIMIT = 0.03

# 基准成分股权重合计下限。成分股是基准权重大于 0 的股票。
# 默认 0.80，组合里这些股票的权重合计必须大于 80%。
CONSTITUENT_SHARE_MIN = 0.80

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


def _project_simplex_box(weight: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """投影到 lb ≤ w ≤ ub 且权重和为 1。"""
    floor = np.asarray(lower, dtype=float).copy()
    cap = np.maximum(np.asarray(upper, dtype=float), floor)
    floor_sum = float(floor.sum())
    if floor_sum >= 1.0 - 1e-12:
        return floor / floor_sum if floor_sum > 0 else np.full(len(weight), 1.0 / len(weight))
    values = np.clip(np.asarray(weight, dtype=float), floor, cap)
    for _ in range(40):
        total = float(values.sum())
        if abs(total - 1.0) < 1e-10:
            break
        if total > 1.0:
            slack = np.maximum(0.0, values - floor)
            slack_sum = float(slack.sum())
            if slack_sum <= 1e-15:
                break
            values = np.minimum(cap, floor + slack * ((1.0 - floor_sum) / slack_sum))
        else:
            room = np.maximum(0.0, cap - values)
            room_sum = float(room.sum())
            if room_sum <= 1e-15:
                break
            values = np.minimum(cap, values + (1.0 - total) * room / room_sum)
    return values


def _constituent_share(weight, constituent_mask) -> float:
    if constituent_mask is None or not np.any(constituent_mask):
        return 1.0
    return float(np.sum(weight[constituent_mask]))


def _repair_constituent_share(values, lower, upper, constituent_mask, constituent_share_min) -> np.ndarray:
    """成分股占比不够时，把非成分股权重挪到成分股上。"""
    if constituent_mask is None or constituent_share_min <= 0 or not np.any(constituent_mask):
        return values
    share = _constituent_share(values, constituent_mask)
    if share + 1e-10 >= constituent_share_min:
        return values
    need = constituent_share_min - share
    donors = ~constituent_mask
    give = np.maximum(0.0, values - lower)
    give[~donors] = 0.0
    take = np.maximum(0.0, upper - values)
    take[~constituent_mask] = 0.0
    movable = min(need, float(give.sum()), float(take.sum()))
    if movable <= 1e-12:
        return values
    if float(give.sum()) > 0:
        values = values - movable * give / float(give.sum())
    if float(take.sum()) > 0:
        values = values + movable * take / float(take.sum())
    return np.minimum(upper, np.maximum(lower, values))


def _project_feasible(
    weight,
    lower,
    upper,
    industry,
    industry_lower,
    industry_upper,
    constituent_mask=None,
    constituent_share_min=0.0,
) -> np.ndarray:
    """把权重投到个股边界、满仓、行业边界和成分股占比里。投不动时保持当前点，由调用方检查违约。"""
    values = _project_simplex_box(weight, lower, upper)
    values = _repair_constituent_share(values, lower, upper, constituent_mask, constituent_share_min)
    if industry.size == 0:
        return _project_simplex_box(values, lower, upper)
    for _ in range(24):
        industry_weight = industry.T @ values
        over = industry_weight - industry_upper
        under = industry_lower - industry_weight
        over_max = float(np.max(over)) if len(over) else 0.0
        under_max = float(np.max(under)) if len(under) else 0.0
        share_gap = max(constituent_share_min - _constituent_share(values, constituent_mask), 0.0)
        if max(over_max, under_max, share_gap, 0.0) <= 1e-8 and abs(float(values.sum()) - 1.0) <= 1e-8:
            break
        if over_max >= under_max and over_max > 1e-8:
            column = int(np.argmax(over))
            member = industry[:, column] > 0.5
            room = np.maximum(0.0, values - lower)
            room[~member] = 0.0
            room_sum = float(room.sum())
            if room_sum <= 1e-12:
                break
            values = values - np.minimum(room, over_max * room / room_sum)
        elif under_max > 1e-8:
            column = int(np.argmax(under))
            member = industry[:, column] > 0.5
            room = np.maximum(0.0, upper - values)
            room[~member] = 0.0
            room_sum = float(room.sum())
            if room_sum <= 1e-12:
                break
            values = np.minimum(upper, values + under_max * room / room_sum)
        values = _repair_constituent_share(values, lower, upper, constituent_mask, constituent_share_min)
        values = _project_simplex_box(values, lower, upper)
    return values


def _portfolio_violation(
    weight,
    lower,
    upper,
    industry,
    industry_lower,
    industry_upper,
    constituent_mask=None,
    constituent_share_min=0.0,
):
    budget_gap = abs(float(np.sum(weight) - 1.0)) if FULLY_INVESTED else 0.0
    stock_violation = max(float(np.max(lower - weight)), float(np.max(weight - upper)), 0.0)
    industry_weight = industry.T @ weight
    industry_violation = max(
        float(np.max(industry_lower - industry_weight)),
        float(np.max(industry_weight - industry_upper)),
        0.0,
    )
    share_violation = max(constituent_share_min - _constituent_share(weight, constituent_mask), 0.0)
    return max(budget_gap, stock_violation, industry_violation, share_violation), industry_weight


def _tracking_error_of(weight, benchmark, exposure, covariance, specific) -> float:
    _, _, _, active_variance = _active_risk(weight, benchmark, exposure, covariance, specific)
    return float(np.sqrt(max(active_variance, 0.0)))


def _feasible_enough(
    weight,
    lower,
    upper,
    industry,
    industry_lower,
    industry_upper,
    benchmark,
    exposure,
    covariance,
    specific,
    tracking_limit,
    constituent_mask=None,
    constituent_share_min=0.0,
) -> bool:
    violation, _ = _portfolio_violation(
        weight, lower, upper, industry, industry_lower, industry_upper, constituent_mask, constituent_share_min
    )
    if violation > 1e-4:
        return False
    return _tracking_error_of(weight, benchmark, exposure, covariance, specific) <= tracking_limit + 1e-4


def _project_onto_feasible(
    weight,
    lower,
    upper,
    industry,
    industry_lower,
    industry_upper,
    exposure,
    covariance,
    specific,
    benchmark,
    tracking_limit,
    constituent_mask=None,
    constituent_share_min=0.0,
) -> np.ndarray:
    """把权重投影到个股边界、行业边界、满仓、成分股占比和事前跟踪误差上限里。

    投影是欧氏距离最近的可行点。可行域是空的就报错，不放宽硬约束。
    """
    target = np.asarray(weight, dtype=float).copy()
    n_names = target.shape[0]
    n_factors = exposure.shape[1]
    n_industry = industry.shape[1]
    if _feasible_enough(
        target, lower, upper, industry, industry_lower, industry_upper,
        benchmark, exposure, covariance, specific, tracking_limit,
        constituent_mask, constituent_share_min,
    ):
        return target

    blocks = []
    rhs = []
    if FULLY_INVESTED:
        blocks.append(sp.csc_matrix(np.ones((1, n_names))))
        rhs.append(np.array([1.0]))
    blocks.append(sp.eye(n_names, format="csc"))
    rhs.append(np.asarray(upper, dtype=float))
    blocks.append(-sp.eye(n_names, format="csc"))
    rhs.append(-np.asarray(lower, dtype=float))
    if n_industry:
        industry_matrix = sp.csc_matrix(industry)
        blocks.append(industry_matrix.T)
        rhs.append(np.asarray(industry_upper, dtype=float))
        blocks.append(-industry_matrix.T)
        rhs.append(-np.asarray(industry_lower, dtype=float))
    share_rows = 0
    if constituent_mask is not None and constituent_share_min > 0 and np.any(constituent_mask):
        share_row = np.zeros((1, n_names))
        share_row[0, constituent_mask] = -1.0
        blocks.append(sp.csc_matrix(share_row))
        rhs.append(np.array([-float(constituent_share_min)]))
        share_rows = 1

    factor_sqrt = _factor_sqrt(covariance)
    specific_scale = np.sqrt(np.maximum(specific, 0.0))
    cone_rows = 1 + n_names + n_factors
    cone = np.zeros((cone_rows, n_names))
    cone_rhs = np.zeros(cone_rows)
    cone_rhs[0] = float(tracking_limit)
    for name in range(n_names):
        scale = float(specific_scale[name])
        cone[1 + name, name] = -scale
        cone_rhs[1 + name] = -scale * float(benchmark[name])
    load = factor_sqrt.T @ exposure.T
    cone[1 + n_names:, :] = -load
    cone_rhs[1 + n_names:] = -(load @ benchmark)
    blocks.append(sp.csc_matrix(cone))
    rhs.append(cone_rhs)

    cones = []
    if FULLY_INVESTED:
        cones.append(clarabel.ZeroConeT(1))
    n_inequality = 2 * n_names + (2 * n_industry if n_industry else 0) + share_rows
    cones.append(clarabel.NonnegativeConeT(n_inequality))
    cones.append(clarabel.SecondOrderConeT(cone_rows))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(SOLVER_MAX_ITER)
    settings.tol_feas = float(SOLVER_TOL)
    settings.tol_gap_abs = float(SOLVER_TOL)
    settings.tol_gap_rel = float(SOLVER_TOL)
    solver = clarabel.DefaultSolver(
        sp.eye(n_names, format="csc"),
        -target,
        sp.vstack(blocks, format="csc"),
        np.concatenate(rhs),
        cones,
        settings,
    )
    solution = solver.solve()
    status = str(solution.status)
    projected = np.asarray(solution.x[:n_names], dtype=float).copy()
    usable = "Solved" in status or "InsufficientProgress" in status or "MaxIterations" in status
    if usable and np.all(np.isfinite(projected)) and _feasible_enough(
        projected, lower, upper, industry, industry_lower, industry_upper,
        benchmark, exposure, covariance, specific, tracking_limit,
        constituent_mask, constituent_share_min,
    ):
        return projected

    fallback = _project_feasible(
        target, lower, upper, industry, industry_lower, industry_upper, constituent_mask, constituent_share_min
    )
    if _feasible_enough(
        fallback, lower, upper, industry, industry_lower, industry_upper,
        benchmark, exposure, covariance, specific, tracking_limit,
        constituent_mask, constituent_share_min,
    ):
        return fallback
    raise RuntimeError(
        f"优化失败，求解器状态为 {status}，权重没能投影回可行域。"
        "代码不会自动放宽满仓、禁止做空、个股偏离、行业偏离、成分股占比和事前跟踪误差上限。"
    )


def _weights_from_solver(
    solution,
    lower,
    upper,
    industry,
    industry_lower,
    industry_upper,
    exposure,
    covariance,
    specific,
    benchmark,
    tracking_limit,
    constituent_mask=None,
    constituent_share_min=0.0,
):
    """收下求解器的权重。最后没有收敛，或点落在可行域外面时，投影回可行域。"""
    status = str(solution.status)
    weight = np.asarray(solution.x[: len(lower)], dtype=float).copy()
    if not np.all(np.isfinite(weight)):
        raise RuntimeError(f"优化失败，求解器状态为 {status}，权重含有非有限数值。")
    if LONG_ONLY:
        weight = np.maximum(weight, 0.0)
    usable = "Solved" in status or "InsufficientProgress" in status or "MaxIterations" in status
    if not usable:
        raise RuntimeError(
            f"优化失败，求解器状态为 {status}。"
            "若状态是不可行，说明满仓、禁止做空、个股偏离、行业偏离、成分股占比和事前跟踪误差上限没有公共解；"
            "代码不会自动放宽硬约束。"
        )
    converged = "Solved" in status and _feasible_enough(
        weight, lower, upper, industry, industry_lower, industry_upper,
        benchmark, exposure, covariance, specific, tracking_limit,
        constituent_mask, constituent_share_min,
    )
    if not converged:
        weight = _project_onto_feasible(
            weight, lower, upper, industry, industry_lower, industry_upper,
            exposure, covariance, specific, benchmark, tracking_limit,
            constituent_mask, constituent_share_min,
        )
        status = f"{status}+projected"
    violation, industry_weight = _portfolio_violation(
        weight, lower, upper, industry, industry_lower, industry_upper, constituent_mask, constituent_share_min
    )
    return weight, status, violation, industry_weight


def _validate_settings() -> None:
    if HORIZON_DAYS < 1 or int(HORIZON_DAYS) != HORIZON_DAYS:
        raise ValueError("HORIZON_DAYS 必须是正整数。")
    if TRADING_DAYS_PER_YEAR < 1 or int(TRADING_DAYS_PER_YEAR) != TRADING_DAYS_PER_YEAR:
        raise ValueError("TRADING_DAYS_PER_YEAR 必须是正整数。")
    if not np.isfinite(TRACKING_ERROR_LIMIT) or TRACKING_ERROR_LIMIT < 0:
        raise ValueError("TRACKING_ERROR_LIMIT 必须是非负有限数值。")
    for name, rate in (
        ("BROKER_COMMISSION", BROKER_COMMISSION),
        ("TRANSFER_FEE", TRANSFER_FEE),
        ("STAMP_TAX", STAMP_TAX),
        ("BUY_COMMISSION", BUY_COMMISSION),
        ("SELL_COMMISSION", SELL_COMMISSION),
    ):
        if not np.isfinite(rate) or rate < 0:
            raise ValueError(f"{name} 必须是非负有限数值。")
    if SLIPPAGE < 0 or not np.isfinite(SLIPPAGE):
        raise ValueError("SLIPPAGE 必须是非负有限数值。")
    if not np.isfinite(TOTAL_ASSET) or TOTAL_ASSET <= 0:
        raise ValueError("TOTAL_ASSET 必须是正数。")
    if not np.isfinite(IMPACT_COST_LIMIT) or IMPACT_COST_LIMIT <= 0:
        raise ValueError("IMPACT_COST_LIMIT 必须是正数。")
    if not np.isfinite(CONSTITUENT_WEIGHT_FLOOR) or CONSTITUENT_WEIGHT_FLOOR < 0 or CONSTITUENT_WEIGHT_FLOOR > 1:
        raise ValueError("CONSTITUENT_WEIGHT_FLOOR 必须在 0 和 1 之间。")
    if not np.isfinite(CONSTITUENT_SHARE_MIN) or CONSTITUENT_SHARE_MIN < 0 or CONSTITUENT_SHARE_MIN > 1:
        raise ValueError("CONSTITUENT_SHARE_MIN 必须在 0 和 1 之间。")
    if SOLVER_MAX_ITER < 1 or SOLVER_TOL <= 0:
        raise ValueError("求解器迭代次数和精度设置无效。")


def _horizon_days(value) -> int:
    """省略时用参数区的持仓期。协方差和特异方差都乘这个天数。"""
    if value is None:
        value = HORIZON_DAYS
    horizon = float(np.asarray(value))
    if not np.isfinite(horizon) or horizon < 1 or int(horizon) != horizon:
        raise ValueError("持仓期必须是正整数。")
    return int(horizon)


def _tracking_limit(value) -> float:
    """省略时用参数区的年化事前跟踪误差上限。"""
    if value is None:
        value = TRACKING_ERROR_LIMIT
    limit = float(np.asarray(value))
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("年化事前跟踪误差上限必须是非负有限数值。")
    return limit


def _horizon_tracking_limit(annual_limit: float, horizon: int) -> float:
    """把年化跟踪误差上限换到持仓期。方差按交易日数成比例。"""
    return annual_limit * float(np.sqrt(horizon / TRADING_DAYS_PER_YEAR))


def _factor_sqrt(covariance: np.ndarray) -> np.ndarray:
    """返回 L，使 ||L' f||^2 = f' F f。零特征值保留为 0，不把协方差补成满秩。"""
    values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    return vectors * np.sqrt(np.clip(values, 0.0, None))


def _tracking_cone(n_variables, y_index, exposure, covariance, specific, benchmark, limit):
    """二阶锥：sqrt(主动特异方差 + 主动因子方差) <= 事前跟踪误差上限。

    因子部分用 y = X' w，所以锥里放的是 L'(y - X' w_b)，不形成 N×N 协方差。
    """
    n_names, n_factors = exposure.shape
    factor_sqrt = _factor_sqrt(covariance)
    specific_scale = np.sqrt(np.maximum(specific, 0.0))
    benchmark_factor = factor_sqrt.T @ (exposure.T @ benchmark)
    n_cone = 1 + n_names + n_factors
    rows = []
    cols = []
    data = []
    rhs = np.zeros(n_cone)
    rhs[0] = limit
    for name in range(n_names):
        scale = float(specific_scale[name])
        if scale == 0.0:
            continue
        rows.append(1 + name)
        cols.append(name)
        data.append(-scale)
        rhs[1 + name] = -scale * float(benchmark[name])
    load = factor_sqrt.T
    for row in range(n_factors):
        rhs[1 + n_names + row] = -float(benchmark_factor[row])
        for column in range(n_factors):
            value = -float(load[row, column])
            if value == 0.0:
                continue
            rows.append(1 + n_names + row)
            cols.append(y_index + column)
            data.append(value)
    matrix = sp.coo_matrix((data, (rows, cols)), shape=(n_cone, n_variables)).tocsc()
    return matrix, rhs


def _active_risk(weight, benchmark, exposure, covariance, specific):
    active = weight - benchmark
    active_factor = exposure.T @ active
    factor_variance = float(active_factor @ covariance @ active_factor)
    specific_variance_portfolio = float(np.sum(specific * active ** 2))
    active_variance = factor_variance + specific_variance_portfolio
    return active, factor_variance, specific_variance_portfolio, active_variance


def _require_tracking(active_variance: float, horizon_limit: float, annual_limit: float, horizon: int) -> float:
    tracking = float(np.sqrt(max(active_variance, 0.0)))
    if tracking > horizon_limit + 1e-4:
        annual = tracking * float(np.sqrt(TRADING_DAYS_PER_YEAR / horizon))
        raise RuntimeError(
            f"优化失败，持仓期事前跟踪误差为 {tracking:.6f}（年化 {annual:.6f}），"
            f"超过年化上限 {annual_limit:.6f} 换算得到的持仓期上限 {horizon_limit:.6f}。"
            "代码不会自动放宽硬约束。"
        )
    return tracking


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


def _as_cost_vector(value, n_names: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        if not np.isfinite(array) or array < 0:
            raise ValueError(f"{name} 必须是非负有限数值。")
        return np.full(n_names, float(array))
    if array.shape != (n_names,) or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} 必须是非负标量，或长度为 {n_names} 的非负向量。")
    return array


def _impact_model(
    average_volume,
    average_volatility,
    n_names: int,
    total_asset: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """由近 20 日平均成交额和平均收益波动率得到冲击系数。

    平均成交额必须和总资产同一货币单位，不是股数。
    交易金额 = |Δw| × 总资产。冲击比例 = σ × sqrt(交易金额 / 平均成交额)，
    计费时最高取 IMPACT_COST_LIMIT。没有成交额时公式比例没有上界，整笔按这个上限计。
    返回 (冲击系数 k, 是否整笔按上限计)。组合收益口径的冲击成本 = min(k |Δw|^{3/2}, 上限 × |Δw|)。
    """
    asset = TOTAL_ASSET if total_asset is None else float(total_asset)
    if not np.isfinite(asset) or asset <= 0:
        raise ValueError("总资产必须是正数。")
    volume = _as_float(average_volume, "平均成交额")
    volatility = _as_float(average_volatility, "平均收益波动率")
    if volume.shape != (n_names,) or np.any(volume < 0):
        raise ValueError(f"平均成交额必须是长度为 {n_names} 的非负数组。")
    if volatility.shape != (n_names,) or np.any(volatility < 0):
        raise ValueError(f"平均收益波动率必须是长度为 {n_names} 的非负数组。")
    coefficient = np.zeros(n_names)
    charge_at_cap = volume <= 0
    priced = (volume > 0) & (volatility > 0)
    coefficient[priced] = volatility[priced] * np.sqrt(asset / volume[priced])
    return coefficient, charge_at_cap


def _optimize_with_market_cost(
    score,
    expected,
    exposure,
    covariance,
    specific,
    industry,
    benchmark,
    previous,
    lower,
    upper,
    industry_lower,
    industry_upper,
    industry_limit,
    benchmark_industry,
    commission_buy,
    commission_sell,
    slippage,
    impact_coefficient,
    charge_at_cap,
    tracking_limit,
    annual_tracking_limit,
    horizon,
    constituent_mask=None,
    constituent_share_min=0.0,
) -> dict:
    """换手成本 = 手续费 + 滑点 + 冲击。

    手续费和滑点都是 |Δw| 上的固定比例，买卖分开记。冲击按公式计算后在 2% 处截断，
    截断只改费用，不改权重，也不把这笔成交变成不可行。没有成交额时公式没有上界，整笔按 2% 计。
    """
    n_names = score.shape[0]
    n_factors = exposure.shape[1]
    n_industry = industry.shape[1]
    buy = _as_cost_vector(commission_buy, n_names, "买入手续费")
    sell = _as_cost_vector(commission_sell, n_names, "卖出手续费")
    slippage_rate = float(slippage)
    if not np.isfinite(slippage_rate) or slippage_rate < 0:
        raise ValueError("滑点必须是非负有限数值。")
    impact = np.asarray(impact_coefficient, dtype=float)
    at_cap = np.asarray(charge_at_cap, dtype=bool)
    if impact.shape != (n_names,) or at_cap.shape != (n_names,):
        raise ValueError("冲击系数和封顶标记的长度必须等于股票数。")

    # 变量：[w, 买入 t_b, 卖出 t_s, 因子暴露 y, 冲击辅助 s]
    n_variables = 4 * n_names + n_factors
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
        equalities.append(_row(
            ones,
            sp.csc_matrix((1, n_names)),
            sp.csc_matrix((1, n_names)),
            sp.csc_matrix((1, n_factors)),
            sp.csc_matrix((1, n_names)),
        ))
        equality_rhs.append(np.array([1.0]))
    equalities.append(_row(
        -exposure_matrix.T,
        zeros_kn,
        zeros_kn,
        sp.eye(n_factors, format="csc"),
        sp.csc_matrix((n_factors, n_names)),
    ))
    equality_rhs.append(np.zeros(n_factors))

    inequalities = [
        _row(eye, -eye, zeros_nn, zeros_nk, zeros_nn),          # w - t_b <= previous
        _row(-eye, zeros_nn, -eye, zeros_nk, zeros_nn),         # -w - t_s <= -previous
        _row(zeros_nn, -eye, zeros_nn, zeros_nk, zeros_nn),     # -t_b <= 0
        _row(zeros_nn, zeros_nn, -eye, zeros_nk, zeros_nn),     # -t_s <= 0
        _row(eye, zeros_nn, zeros_nn, zeros_nk, zeros_nn),
        _row(-eye, zeros_nn, zeros_nn, zeros_nk, zeros_nn),
        _row(industry_matrix.T, sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_factors)), sp.csc_matrix((n_industry, n_names))),
        _row(-industry_matrix.T, sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_names)), sp.csc_matrix((n_industry, n_factors)), sp.csc_matrix((n_industry, n_names))),
    ]
    inequality_rhs = [
        previous,
        -previous,
        np.zeros(n_names),
        np.zeros(n_names),
        upper,
        -lower,
        industry_upper,
        -industry_lower,
    ]
    if constituent_mask is not None and constituent_share_min > 0 and np.any(constituent_mask):
        share_row = np.zeros((1, n_variables))
        share_row[0, :n_names] = np.where(constituent_mask, -1.0, 0.0)
        inequalities.append(sp.csc_matrix(share_row))
        inequality_rhs.append(np.array([-float(constituent_share_min)]))
    inequality_rhs = np.concatenate(inequality_rhs)

    # 每个股票一个幂锥：(s, 1, t_b + t_s)，α=2/3 时 s^{2/3} >= t，即 s >= t^{3/2}。
    power_rows = 3 * n_names
    power_data = []
    power_row = []
    power_col = []
    s_offset = 3 * n_names + n_factors
    for i in range(n_names):
        base = 3 * i
        power_data.append(-1.0)
        power_row.append(base)
        power_col.append(s_offset + i)
        power_data.append(-1.0)
        power_row.append(base + 2)
        power_col.append(n_names + i)
        power_data.append(-1.0)
        power_row.append(base + 2)
        power_col.append(2 * n_names + i)
    power_matrix = sp.coo_matrix((power_data, (power_row, power_col)), shape=(power_rows, n_variables)).tocsc()
    power_rhs = np.zeros(power_rows)
    power_rhs[1::3] = 1.0

    tracking_matrix, tracking_rhs = _tracking_cone(
        n_variables, 3 * n_names, exposure, covariance, specific, benchmark, tracking_limit
    )
    constraint_matrix = sp.vstack([*equalities, *inequalities, power_matrix, tracking_matrix], format="csc")
    constraint_rhs = np.concatenate([*equality_rhs, inequality_rhs, power_rhs, tracking_rhs])
    n_equality = sum(block.shape[0] for block in equalities)
    n_inequality = inequality_rhs.shape[0]
    quadratic = sp.csc_matrix((n_variables, n_variables))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(SOLVER_MAX_ITER)
    settings.tol_feas = float(SOLVER_TOL)
    settings.tol_gap_abs = float(SOLVER_TOL)
    settings.tol_gap_rel = float(SOLVER_TOL)
    cones = [clarabel.ZeroConeT(n_equality), clarabel.NonnegativeConeT(n_inequality)]
    cones.extend(clarabel.PowerConeT(2.0 / 3.0) for _ in range(n_names))
    cones.append(clarabel.SecondOrderConeT(tracking_matrix.shape[0]))

    def _solve(capped: np.ndarray) -> dict:
        # 未封顶的股票目标系数是 k，对应成本 k |Δw|^{3/2}。已封顶的股票改收 2% × |Δw|。
        power_coefficient = np.where(capped, 0.0, impact)
        linear_impact = np.where(capped, IMPACT_COST_LIMIT, 0.0)
        linear = np.concatenate([
            -expected,
            buy + slippage_rate + linear_impact,
            sell + slippage_rate + linear_impact,
            np.zeros(n_factors),
            power_coefficient,
        ])
        solver = clarabel.DefaultSolver(quadratic, linear, constraint_matrix, constraint_rhs, cones, settings)
        solution = solver.solve()
        weight, status, worst_violation, industry_weight = _weights_from_solver(
            solution,
            lower,
            upper,
            industry,
            industry_lower,
            industry_upper,
            exposure,
            covariance,
            specific,
            benchmark,
            tracking_limit,
            constituent_mask,
            constituent_share_min,
        )
        return _solve_from_weight(weight, status, worst_violation, industry_weight)

    def _solve_from_weight(weight, status, worst_violation=None, industry_weight=None) -> dict:
        if worst_violation is None or industry_weight is None:
            worst_violation, industry_weight = _portfolio_violation(
                weight, lower, upper, industry, industry_lower, industry_upper, constituent_mask, constituent_share_min
            )
        traded_buy = np.maximum(weight - previous, 0.0)
        traded_sell = np.maximum(previous - weight, 0.0)
        traded = traded_buy + traded_sell
        active, factor_variance, specific_variance_portfolio, active_variance = _active_risk(
            weight, benchmark, exposure, covariance, specific
        )
        tracking_error = _require_tracking(active_variance, tracking_limit, annual_tracking_limit, horizon)
        commission_cost = float(np.sum(buy * traded_buy + sell * traded_sell))
        slippage_cost = float(slippage_rate * np.sum(traded))
        formula_cost = impact * np.power(np.maximum(traded, 0.0), 1.5)
        capped_cost = IMPACT_COST_LIMIT * traded
        charged = np.where(at_cap, capped_cost, np.minimum(formula_cost, capped_cost))
        impact_cost = float(np.sum(charged))
        transaction_cost = commission_cost + slippage_cost + impact_cost
        portfolio_expected = float(expected @ weight)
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
            "tracking_error": tracking_error,
            "tracking_error_annual": tracking_error * float(np.sqrt(TRADING_DAYS_PER_YEAR / horizon)),
            "tracking_error_limit": tracking_limit,
            "tracking_error_limit_annual": annual_tracking_limit,
            "turnover_one_way": float(0.5 * traded.sum()),
            "turnover_two_way": float(traded.sum()),
            "transaction_cost": transaction_cost,
            "commission_cost": commission_cost,
            "slippage_cost": slippage_cost,
            "impact_cost": impact_cost,
            "utility": portfolio_expected - transaction_cost,
            "solver_status": status,
            "max_constraint_violation": worst_violation,
            "n_stock_at_lower": int(np.sum(weight <= lower + 1e-6)),
            "n_stock_at_upper": int(np.sum(weight >= upper - 1e-6)),
            "n_industry_at_bound": int(
                np.sum(np.abs(np.abs(industry_weight - benchmark_industry) - industry_limit) <= 1e-6)
            ),
            "constituent_share": _constituent_share(weight, constituent_mask),
            "_traded": traded,
        }

    # 公式比例超过 2% 时，费用改按 2% 计再解一次，让优化看到截断后的费用。权重保持求解结果，不因冲击超限去投影。
    capped = at_cap.copy()
    result = None
    for _ in range(8):
        result = _solve(capped)
        rate = impact * np.sqrt(np.maximum(result["_traded"], 0.0))
        new_capped = at_cap | (rate > IMPACT_COST_LIMIT + 1e-6)
        if np.array_equal(new_capped, capped):
            break
        capped = new_capped
    result.pop("_traded", None)
    return result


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
    average_volume,
    average_volatility,
    trade_cost=None,
    stock_deviation=None,
    industry_deviation=None,
    constituent_weight_floor=None,
    buy_cost=None,
    sell_cost=None,
    tracking_error_limit=None,
    horizon_days=None,
    total_asset=None,
    slippage=None,
    constituent_share_min=None,
) -> dict:
    """求解带换手成本、硬偏离约束和事前跟踪误差上限的组合。

    最大化

        α' w - (手续费 + 滑点 + 冲击成本)

    并要求

        sqrt( (w - w_b)' Σ (w - w_b) ) <= 事前跟踪误差上限

    买入手续费默认是万 2.5 佣金加过户费，卖出再加印花税。滑点仍是 |Δw| 上的固定比例。冲击成本由近 20 日平均成交额和平均收益波动率计算：

        冲击比例 = min(σ × sqrt(|Δw| × 总资产 / 平均成交额), 2%)
        冲击成本 = 冲击比例 × |Δw|

    比例高于 2 个百分点时，费用按 2 个百分点计算，这笔成交仍然允许。

    Σ = X F X' + diag(特异方差)，但不形成 N×N 矩阵。因子暴露用辅助变量 y = X' w
    表示，跟踪误差约束写成这些因子暴露和特异方差上的二阶锥。

    送进来的是因子得分 s 和 IC，不是已经换算好的预期收益。个股预期收益在这里合成：

        α_i = IC_i × σ_i × s_i

    传入的因子协方差和特异方差是日频。这里先乘持仓期天数，σ_i 再用放大后的特异方差开平方，
    也就是日频特异波动乘以持仓期天数的平方根。s_i 按截面标准化后的得分使用，截面标准差为 1 时，
    IC 就是得分和随后这个持仓期收益的相关系数。

    基准固定时，α' w 和 α' (w - w_b) 只差一个常数，最优权重相同。跟踪误差约束的是
    相对基准的主动风险，不是组合相对现金的绝对波动。上限和协方差使用同一个预测期。

    参数
    ----
    factor_alpha :
        形状 (N,) 的因子得分。截面标准化后使用，标准差应为 1。
    information_coefficient :
        IC。标量时所有股票共用；形状 (N,) 时按股票给出。
    factor_exposure :
        形状 (N, K)，通常就是波动估计返回的 factor_exposure。
    factor_covariance :
        形状 (K, K) 的日频因子协方差，通常就是波动估计返回的 factor_covariance。
    specific_variance :
        形状 (N,) 的日频特异方差，不是标准差。优化器乘以持仓期天数。
    industry_exposure :
        形状 (N, I)，每行之和为 1。
    benchmark_weight :
        形状 (N,) 的基准个股权重，和为 1。
    benchmark_industry_weight :
        形状 (I,) 的基准行业权重，和为 1。行业硬约束以这组权重为中心，
        不会在优化器内部用个股权重重新汇总。
    previous_weight :
        形状 (N,) 的已有持仓，换手按它和目标权重的差计算。没有旧持仓、又按相对基准的交易计成本时，传入基准权重。
    average_volume :
        形状 (N,) 的近 20 个交易日平均成交额，和 TOTAL_ASSET 同一货币单位。
    average_volatility :
        形状 (N,) 的近 20 个交易日平均收益波动率。日波动或持仓期波动由调用方决定，
        要和希望扣减的冲击成本同一个口径。
    trade_cost, buy_cost, sell_cost, stock_deviation, industry_deviation, constituent_weight_floor :
        省略时使用参数区的标量。也可以按股票传入向量。
        买入默认 BUY_COMMISSION，卖出默认 SELL_COMMISSION。
        buy_cost、sell_cost 分别覆盖对应一侧。只传 trade_cost 时，没单独覆盖的一侧都用这个数。
        constituent_weight_floor 只抬高基准权重大于 0 的股票的持仓下限。
    tracking_error_limit :
        年化事前跟踪误差上限。省略时使用参数区的 TRACKING_ERROR_LIMIT。
        程序把它换成持仓期上限再写进约束：年化上限 × sqrt(持仓期 / 252)。
    constituent_share_min :
        基准成分股权重合计下限。省略时使用参数区的 CONSTITUENT_SHARE_MIN。
        成分股是基准权重大于 0 的股票。
    horizon_days :
        持仓期交易日数。省略时使用参数区的 HORIZON_DAYS。日频因子协方差和日频特异方差都乘这个数。
    total_asset :
        组合总资产。省略时使用参数区的 TOTAL_ASSET。冲击成本按 |Δw| × 总资产 / 成交额计算。
    slippage :
        买卖双边滑点费率。省略时使用参数区的 SLIPPAGE。

    返回
    ----
    dict
        weight 是最优权重。utility 是 α'w 减去手续费、滑点和冲击成本，越大越好。跟踪误差不进入效用，
        只作为硬约束。tracking_error 是持仓期事前跟踪误差，tracking_error_annual 是把它按
        sqrt(252 / 持仓期) 换回的年化数。这里的 α 是
        IC × 特异波动 × 因子得分。求解失败或硬约束互相冲突时抛出异常。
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

    horizon = _horizon_days(horizon_days)
    covariance = horizon * _symmetrize_covariance(covariance)
    specific = horizon * specific
    expected = ic * np.sqrt(specific) * score
    stock_limit = _limit(stock_deviation, n_names, STOCK_DEVIATION_LIMIT, "个股偏离上限")
    industry_limit = _limit(industry_deviation, n_industry, INDUSTRY_DEVIATION_LIMIT, "行业偏离上限")

    lower = benchmark - stock_limit
    upper = benchmark + stock_limit
    if LONG_ONLY:
        lower = np.maximum(lower, 0.0)
    constituent_floor = _limit(
        constituent_weight_floor, n_names, CONSTITUENT_WEIGHT_FLOOR, "成分股权重下限"
    )
    if np.any(constituent_floor > 1.0):
        raise ValueError("成分股权重下限不能大于 1。")
    lower = np.where(benchmark > 0, np.maximum(lower, constituent_floor), lower)
    if np.any(lower > upper + 1e-10):
        raise ValueError(
            "个股权重下限高于上限。基准权重为负且禁止做空，"
            "或成分股权重下限高于该股票的偏离上限时，会出现这个冲突。"
        )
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
    constituent_mask = benchmark > 0
    if constituent_share_min is None:
        share_min = float(CONSTITUENT_SHARE_MIN)
    else:
        share_min = float(np.asarray(constituent_share_min))
    if not np.isfinite(share_min) or share_min < 0 or share_min > 1:
        raise ValueError("基准成分股占比下限必须在 0 和 1 之间。")
    if share_min > 0 and float(upper[constituent_mask].sum()) < share_min - 1e-8:
        raise ValueError(
            f"成分股上限之和为 {float(upper[constituent_mask].sum()):.4f}，低于成分股占比下限 {share_min:.4f}。"
        )
    annual_tracking_limit = _tracking_limit(tracking_error_limit)
    tracking_limit = _horizon_tracking_limit(annual_tracking_limit, horizon)

    impact_coefficient, charge_at_cap = _impact_model(
        average_volume, average_volatility, n_names, total_asset=total_asset
    )
    slippage_rate = SLIPPAGE if slippage is None else float(slippage)
    if not np.isfinite(slippage_rate) or slippage_rate < 0:
        raise ValueError("滑点必须是非负有限数值。")
    commission_buy = _as_cost_vector(
        BUY_COMMISSION if buy_cost is None else buy_cost, n_names, "买入手续费"
    )
    commission_sell = _as_cost_vector(
        SELL_COMMISSION if sell_cost is None else sell_cost, n_names, "卖出手续费"
    )
    if trade_cost is not None:
        shared_cost = _as_cost_vector(trade_cost, n_names, "手续费")
        if buy_cost is None:
            commission_buy = shared_cost
        if sell_cost is None:
            commission_sell = shared_cost
    result = _optimize_with_market_cost(
        score=score,
        expected=expected,
        exposure=exposure,
        covariance=covariance,
        specific=specific,
        industry=industry,
        benchmark=benchmark,
        previous=previous,
        lower=lower,
        upper=upper,
        industry_lower=industry_lower,
        industry_upper=industry_upper,
        industry_limit=industry_limit,
        benchmark_industry=benchmark_industry,
        commission_buy=commission_buy,
        commission_sell=commission_sell,
        slippage=slippage_rate,
        impact_coefficient=impact_coefficient,
        charge_at_cap=charge_at_cap,
        tracking_limit=tracking_limit,
        annual_tracking_limit=annual_tracking_limit,
        horizon=horizon,
        constituent_mask=constituent_mask,
        constituent_share_min=share_min,
    )
    result["horizon_days"] = horizon
    return result
