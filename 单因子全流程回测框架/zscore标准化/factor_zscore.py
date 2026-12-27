"""截面因子 z-score 标准化。

处理顺序（按每个截面日期独立计算）：
1. 中位数去极值
2. 缺失值处理（可选）：用同行业均值填充
3. 行业市值中性化：对行业哑变量和 ln(市值) 回归，取残差
4. 标准化：减均值、除以标准差
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def mad_winsorize(series: pd.Series, n_mad: float = 5.0) -> pd.Series:
    """中位数去极值。

    设暴露度序列为 Di，DM 为中位数，DM1 为 |Di - DM| 的中位数。
    大于 DM + n_mad * DM1 的值重设为上界，小于 DM - n_mad * DM1 的值重设为下界。
    缺失值不参与中位数计算，去极值后仍保持缺失。
    """
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return values

    dm = float(valid.median())
    dm1 = float((valid - dm).abs().median())
    if not np.isfinite(dm1) or dm1 == 0.0:
        return values

    lower = dm - n_mad * dm1
    upper = dm + n_mad * dm1
    clipped = values.clip(lower=lower, upper=upper)
    return clipped


def fill_missing_by_industry(
    factor: pd.Series,
    industry: pd.Series,
) -> pd.Series:
    """将因子缺失值填为同行业非缺失个股的平均值。

    若某行业全部缺失，或个股行业本身缺失，则该位置仍保持缺失。
    """
    filled = pd.to_numeric(factor, errors="coerce").copy()
    industry = industry.astype("object")
    industry_mean = filled.groupby(industry, dropna=True).transform("mean")
    missing = filled.isna() & industry.notna()
    filled.loc[missing] = industry_mean.loc[missing]
    return filled


def neutralize_industry_size(
    factor: pd.Series,
    industry: pd.Series,
    market_cap: pd.Series,
) -> pd.Series:
    """行业市值中性化：因子对行业哑变量和 ln(市值) 做 OLS，返回残差。

    回归包含截距，并去掉一个行业哑变量以避免完全共线性。
    因子、行业、市值任一缺失，或市值非正的个股，残差记为缺失。
    """
    y = pd.to_numeric(factor, errors="coerce")
    cap = pd.to_numeric(market_cap, errors="coerce")
    industry = industry.astype("object")

    residual = pd.Series(np.nan, index=factor.index, dtype=float)
    valid = y.notna() & industry.notna() & cap.notna() & (cap > 0)
    if valid.sum() < 3:
        return residual

    y_valid = y.loc[valid].astype(float)
    log_cap = np.log(cap.loc[valid].astype(float))
    dummies = pd.get_dummies(industry.loc[valid], drop_first=True, dtype=float)

    design = pd.concat(
        [
            pd.Series(1.0, index=y_valid.index, name="intercept"),
            dummies,
            log_cap.rename("ln_mktcap"),
        ],
        axis=1,
    )
    x = design.to_numpy(dtype=float)
    y_arr = y_valid.to_numpy(dtype=float)

    if x.shape[0] <= x.shape[1]:
        return residual

    beta, *_ = np.linalg.lstsq(x, y_arr, rcond=None)
    fitted = x @ beta
    residual.loc[valid] = y_arr - fitted
    return residual


def zscore_standardize(series: pd.Series, ddof: int = 1) -> pd.Series:
    """减均值、除以标准差。标准差为 0 或有效样本不足时，有效位置记为 0。"""
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if valid.empty:
        return result

    mean = float(valid.mean())
    std = float(valid.std(ddof=ddof))
    if (not np.isfinite(std)) or std == 0.0 or len(valid) <= ddof:
        result.loc[valid.index] = 0.0
        return result

    result.loc[valid.index] = (valid - mean) / std
    return result


def process_cross_section(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    industry_col: str,
    mktcap_col: str,
    fill_missing: bool = True,
    n_mad: float = 5.0,
    ddof: int = 1,
) -> pd.DataFrame:
    """对单个截面做去极值、可选缺失填充、中性化和 z-score 标准化。"""
    if df.empty:
        return pd.DataFrame(index=df.index, columns=list(factor_cols), dtype=float)

    industry = df[industry_col]
    market_cap = df[mktcap_col]
    output = pd.DataFrame(index=df.index)

    for col in factor_cols:
        winsorized = mad_winsorize(df[col], n_mad=n_mad)
        if fill_missing:
            filled = fill_missing_by_industry(winsorized, industry)
        else:
            filled = winsorized
        neutralized = neutralize_industry_size(filled, industry, market_cap)
        output[col] = zscore_standardize(neutralized, ddof=ddof)

    return output


def standardize_panel(
    df: pd.DataFrame,
    date_col: str,
    factor_cols: Sequence[str],
    industry_col: str,
    mktcap_col: str,
    stock_col: str | None = None,
    fill_missing: bool = True,
    n_mad: float = 5.0,
    ddof: int = 1,
    keep_raw: bool = True,
) -> pd.DataFrame:
    """按截面日期分组，对面板数据做因子 z-score 标准化。

    Parameters
    ----------
    df : 输入表，至少包含截面日期、因子、行业、市值。
    date_col : 截面日期列名。
    factor_cols : 待标准化的因子列名。
    industry_col : 行业列名。
    mktcap_col : 市值列名。
    stock_col : 个股代码列名；提供时会保留在输出中。
    fill_missing : 是否用同行业均值填充缺失因子。
    n_mad : 中位数去极值倍数，默认 5。
    ddof : 标准差自由度，默认 1（样本标准差）。
    keep_raw : 是否在输出中保留原始因子列。
    """
    _validate_columns(df, [date_col, industry_col, mktcap_col, *factor_cols])
    if stock_col is not None:
        _validate_columns(df, [stock_col])

    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    if work[date_col].isna().any():
        raise ValueError(f"列 {date_col} 存在无法解析的日期。")

    pieces: list[pd.DataFrame] = []
    for _, group in work.groupby(date_col, sort=True):
        processed = process_cross_section(
            group,
            factor_cols=factor_cols,
            industry_col=industry_col,
            mktcap_col=mktcap_col,
            fill_missing=fill_missing,
            n_mad=n_mad,
            ddof=ddof,
        )
        pieces.append(processed)

    zscore_df = pd.concat(pieces).reindex(work.index)
    zscore_df = zscore_df.rename(columns={col: f"{col}_zscore" for col in factor_cols})

    id_cols = [date_col]
    if stock_col is not None:
        id_cols.append(stock_col)
    id_cols.extend([industry_col, mktcap_col])

    result = work[id_cols].copy()
    if keep_raw:
        for col in factor_cols:
            result[col] = work[col]
    result = pd.concat([result, zscore_df], axis=1)
    return result.reset_index(drop=True)


def _validate_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"输入数据缺少列: {missing}")
