# -*- coding: utf-8 -*-
"""
多因子收益归因。

核心约定：
    T 日超额收益  相对  T-1 日持仓权重与 T-1 日风格因子暴露。

归因分解（主动收益）：
    超额收益 = 各风格因子贡献 + 市场/截距贡献 + 特质贡献 + 现金贡献 + 未解释残差

用法见同目录 readme.txt。
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CASH_CODES = {
    "CASH",
    "cash",
    "Cash",
    "现金",
    "货币",
    "CNY",
    "RMB",
    "RF",
}

MARKET_FACTOR = "market"
COUNTRY_FACTOR = "country"
SPECIFIC_ITEM = "specific"
CASH_ITEM = "cash"
UNEXPLAINED_ITEM = "unexplained"

EPS = 1e-12


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str).str.replace("/", "-", regex=False))


def _normalize_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def is_cash_code(code: str) -> bool:
    return str(code).strip() in CASH_CODES


def read_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到输入文件: {path}")
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # type: ignore[misc]


def require_columns(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少字段 {missing}，当前字段为 {list(df.columns)}")


def pick_column(df: pd.DataFrame, candidates: Sequence[str], name: str) -> str:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"{name} 需要字段之一 {list(candidates)}，当前字段为 {list(df.columns)}")


def standardize_weight_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    date_col = pick_column(df, ["date", "日期", "trade_date", "datetime"], name)
    code_col = pick_column(df, ["code", "代码", "stock", "ticker", "symbol", "证券代码"], name)
    out = pd.DataFrame(
        {
            "date": _to_datetime(df[date_col]),
            "code": _normalize_code(df[code_col]),
        }
    )
    weight_candidates = ["weight", "权重", "持仓权重", "wt"]
    mv_candidates = ["market_value", "市值", "持仓市值", "mv"]
    has_weight = any(c.lower() in {str(x).strip().lower() for x in df.columns} for c in weight_candidates)
    has_mv = any(c.lower() in {str(x).strip().lower() for x in df.columns} for c in mv_candidates)
    if has_weight:
        wcol = pick_column(df, weight_candidates, name)
        out["weight"] = pd.to_numeric(df[wcol], errors="coerce")
    elif has_mv:
        mcol = pick_column(df, mv_candidates, name)
        out["market_value"] = pd.to_numeric(df[mcol], errors="coerce")
    else:
        raise ValueError(f"{name} 需要 weight/权重 或 market_value/市值 字段")
    return out.dropna(subset=["date", "code"])


def standardize_nav_table(df: pd.DataFrame, name: str, need_asset: bool) -> pd.DataFrame:
    date_col = pick_column(df, ["date", "日期", "trade_date", "datetime"], name)
    ret_col = pick_column(df, ["return", "收益", "收益率", "ret", "daily_return"], name)
    out = pd.DataFrame(
        {
            "date": _to_datetime(df[date_col]),
            "return": pd.to_numeric(df[ret_col], errors="coerce"),
        }
    )
    if need_asset:
        asset_col = pick_column(df, ["total_asset", "总资产", "nav", "资产", "aum"], name)
        out["total_asset"] = pd.to_numeric(df[asset_col], errors="coerce")
    elif any(str(c).strip().lower() in {"total_asset", "总资产", "nav", "aum"} for c in df.columns):
        asset_col = pick_column(df, ["total_asset", "总资产", "nav", "资产", "aum"], name)
        out["total_asset"] = pd.to_numeric(df[asset_col], errors="coerce")
    return out.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")


def standardize_exposure_table(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    date_col = pick_column(df, ["date", "日期", "trade_date", "datetime"], "factor_exposure")
    code_col = pick_column(df, ["code", "代码", "stock", "ticker", "symbol", "证券代码"], "factor_exposure")
    skip = {
        date_col,
        code_col,
        "name",
        "名称",
        "industry",
        "行业",
    }
    factor_cols = []
    for col in df.columns:
        if col in skip:
            continue
        key = str(col).strip().lower()
        if key in {"market_cap", "总市值", "流通市值", "cap", "mktcap"}:
            continue
        factor_cols.append(col)
    if not factor_cols:
        raise ValueError("factor_exposure 中没有可用的风格因子列")
    out = pd.DataFrame(
        {
            "date": _to_datetime(df[date_col]),
            "code": _normalize_code(df[code_col]),
        }
    )
    for col in factor_cols:
        out[str(col).strip()] = pd.to_numeric(df[col], errors="coerce")
    cap_candidates = ["market_cap", "总市值", "流通市值", "cap", "mktcap"]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in cap_candidates:
        if cand.lower() in lower_map:
            out["market_cap"] = pd.to_numeric(df[lower_map[cand.lower()]], errors="coerce")
            break
    factors = [str(c).strip() for c in factor_cols]
    return out.dropna(subset=["date", "code"]), factors


def standardize_stock_return(df: pd.DataFrame) -> pd.DataFrame:
    date_col = pick_column(df, ["date", "日期", "trade_date", "datetime"], "stock_return")
    code_col = pick_column(df, ["code", "代码", "stock", "ticker", "symbol", "证券代码"], "stock_return")
    ret_col = pick_column(df, ["return", "收益", "收益率", "ret", "daily_return"], "stock_return")
    out = pd.DataFrame(
        {
            "date": _to_datetime(df[date_col]),
            "code": _normalize_code(df[code_col]),
            "return": pd.to_numeric(df[ret_col], errors="coerce"),
        }
    )
    return out.dropna(subset=["date", "code"])


def standardize_factor_return(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    date_col = pick_column(df, ["date", "日期", "trade_date", "datetime"], "factor_return")
    out = pd.DataFrame({"date": _to_datetime(df[date_col])})
    factor_cols = []
    for col in df.columns:
        if col == date_col:
            continue
        out[str(col).strip()] = pd.to_numeric(df[col], errors="coerce")
        factor_cols.append(str(col).strip())
    if not factor_cols:
        raise ValueError("factor_return 中没有因子收益列")
    return out.dropna(subset=["date"]).drop_duplicates("date").sort_values("date"), factor_cols


def fill_weights_from_asset(
    weights: pd.DataFrame,
    nav: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    if "weight" in weights.columns:
        return weights
    if "total_asset" not in nav.columns:
        raise ValueError(f"{name} 只有市值、没有权重时，净值表必须提供总资产")
    merged = weights.merge(nav[["date", "total_asset"]], on="date", how="left")
    if merged["total_asset"].isna().any():
        bad = merged.loc[merged["total_asset"].isna(), "date"].dt.strftime("%Y-%m-%d").unique()[:5]
        raise ValueError(f"{name} 部分日期缺少总资产，无法把市值转为权重: {list(bad)}")
    merged["weight"] = merged["market_value"] / merged["total_asset"].replace(0, np.nan)
    return merged[["date", "code", "weight"]]


def _normalize_weight_block(weights: pd.DataFrame, name: str, tol: float) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(weights["date"]),
            "code": weights["code"].astype(str),
            "weight": pd.to_numeric(weights["weight"], errors="coerce").fillna(0.0),
        }
    )
    daily_sum = out.groupby("date", sort=False)["weight"].sum()
    zero_dates = daily_sum.index[daily_sum.abs() < EPS]
    if len(zero_dates):
        bad = pd.Timestamp(zero_dates[0]).strftime("%Y-%m-%d")
        raise ValueError(f"{name} 在 {bad} 权重之和为 0")
    off = daily_sum[(daily_sum - 1.0).abs() > tol]
    for date, total in off.items():
        warnings.warn(
            f"{name} 在 {pd.Timestamp(date).strftime('%Y-%m-%d')} 权重之和为 {float(total):.6f}，已按比例归一到 1",
            RuntimeWarning,
        )
    need_scale = (daily_sum - 1.0).abs() > 1e-8
    if bool(need_scale.any()):
        mapped = out["date"].map(daily_sum)
        scale_rows = out["date"].map(need_scale).fillna(False)
        out.loc[scale_rows, "weight"] = out.loc[scale_rows, "weight"] / mapped.loc[scale_rows]
    if bool(out.duplicated(["date", "code"]).any()):
        out = out.groupby(["date", "code"], as_index=False, sort=False)["weight"].sum()
    return out.reset_index(drop=True)


def normalize_daily_weights(weights: pd.DataFrame, name: str, tol: float = 0.02) -> pd.DataFrame:
    dates = pd.to_datetime(weights["date"])
    parts = []
    for year in sorted(set(dates.dt.year)):
        block = weights.loc[dates.dt.year == year, ["date", "code", "weight"]]
        parts.append(_normalize_weight_block(block, name, tol))
        del block
    return pd.concat(parts, ignore_index=True)


def next_trade_map(dates: Sequence[pd.Timestamp]) -> Dict[pd.Timestamp, pd.Timestamp]:
    ordered = sorted(pd.to_datetime(list(dates)).unique())
    return {ordered[i]: ordered[i + 1] for i in range(len(ordered) - 1)}


def carino_k(rp: float, rb: float) -> float:
    """Carino 多期链接系数。"""
    if rp <= -1 or rb <= -1:
        raise ValueError("收益率小于等于 -100%，无法做对数链接")
    excess = rp - rb
    if abs(excess) < EPS:
        return 1.0 / (1.0 + 0.5 * (rp + rb))
    return (np.log1p(rp) - np.log1p(rb)) / excess


def weighted_factor_exposure(
    weights: pd.DataFrame,
    exposure: pd.DataFrame,
    factors: Sequence[str],
) -> pd.Series:
    stock_w = weights.loc[~weights["code"].map(is_cash_code), ["code", "weight"]]
    merged = stock_w.merge(exposure[["code"] + list(factors)], on="code", how="left")
    expo = {}
    for fac in factors:
        valid = merged[fac].notna()
        expo[fac] = float((merged.loc[valid, "weight"] * merged.loc[valid, fac]).sum())
    covered = float(merged.loc[merged[list(factors)].notna().any(axis=1), "weight"].sum())
    expo["_exposure_coverage"] = covered
    return pd.Series(expo)


def cash_weight(weights: pd.DataFrame) -> float:
    mask = weights["code"].map(is_cash_code)
    return float(weights.loc[mask, "weight"].sum()) if mask.any() else 0.0


def estimate_factor_return_one_day(
    stock_ret: pd.Series,
    exposure: pd.DataFrame,
    factors: Sequence[str],
    add_intercept: bool,
    min_obs: int,
) -> Tuple[pd.Series, pd.Series, int]:
    """
    用 T-1 暴露对 T 日个股收益做截面加权最小二乘，得到 T 日因子收益。
    权重优先使用 sqrt(market_cap)，否则等权。
    """
    df = exposure.merge(stock_ret.rename("return"), left_on="code", right_index=True, how="inner")
    df = df.dropna(subset=["return"] + list(factors))
    n = len(df)
    cols = ([MARKET_FACTOR] if add_intercept else []) + list(factors)
    empty_f = pd.Series({c: np.nan for c in cols})
    empty_e = pd.Series(dtype=float)
    if n < max(min_obs, len(cols) + 2):
        return empty_f, empty_e, n

    x_parts = []
    if add_intercept:
        x_parts.append(np.ones((n, 1)))
    x_parts.append(df[list(factors)].to_numpy(dtype=float))
    x = np.hstack(x_parts)
    y = df["return"].to_numpy(dtype=float)

    if "market_cap" in df.columns and df["market_cap"].notna().sum() >= max(min_obs, len(cols) + 2):
        cap = df["market_cap"].to_numpy(dtype=float)
        cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
        w = np.sqrt(cap)
        if np.isfinite(w).sum() < max(min_obs, len(cols) + 2):
            w = np.ones(n)
        else:
            med = np.nanmedian(w)
            w = np.where(np.isfinite(w), w, med)
    else:
        w = np.ones(n)

    sw = np.sqrt(w)
    xw = x * sw[:, None]
    yw = y * sw
    try:
        beta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    except np.linalg.LinAlgError:
        return empty_f, empty_e, n

    fitted = x @ beta
    resid = y - fitted
    factor_ret = pd.Series(beta, index=cols)
    specific = pd.Series(resid, index=df["code"].values)
    return factor_ret, specific, n


def portfolio_specific_return(
    weights: pd.DataFrame,
    specific: pd.Series,
    stock_ret: pd.Series,
    factor_ret: pd.Series,
    exposure: pd.DataFrame,
    factors: Sequence[str],
    add_intercept: bool,
) -> Tuple[float, float]:
    """
    返回 (特质收益贡献, 股票仓位覆盖率)。
    若某只股票没有回归残差，则用 个股收益 - 暴露·因子收益 现场计算；
    仍缺失时，该股票收益全部计入特质。
    """
    stock_w = weights.loc[~weights["code"].map(is_cash_code), ["code", "weight"]]
    if stock_w.empty:
        return 0.0, 0.0

    expo = exposure.set_index("code")
    contrib = 0.0
    covered = 0.0
    fac_cols = list(factors)
    for code, wt in stock_w.itertuples(index=False):
        wt = float(wt)
        if code in specific.index and np.isfinite(specific.loc[code]):
            contrib += wt * float(specific.loc[code])
            covered += wt
            continue
        if code not in stock_ret.index or not np.isfinite(stock_ret.loc[code]):
            continue
        r = float(stock_ret.loc[code])
        if code in expo.index and factor_ret.notna().all():
            x = expo.loc[code, fac_cols]
            if isinstance(x, pd.DataFrame):
                x = x.iloc[0]
            if x.notna().all():
                fitted = 0.0
                if add_intercept and MARKET_FACTOR in factor_ret.index:
                    fitted += float(factor_ret[MARKET_FACTOR])
                fitted += float(np.dot(x.to_numpy(dtype=float), factor_ret[fac_cols].to_numpy(dtype=float)))
                contrib += wt * (r - fitted)
                covered += wt
                continue
        contrib += wt * r
        covered += wt
    return contrib, covered


def reconstruct_return(
    weights: pd.DataFrame,
    stock_ret: pd.Series,
    cash_ret: float,
) -> Tuple[float, float]:
    stock_w = weights.loc[~weights["code"].map(is_cash_code)]
    merged_ret = stock_w["code"].map(stock_ret)
    valid = merged_ret.notna()
    equity_ret = float((stock_w.loc[valid, "weight"] * merged_ret.loc[valid]).sum()) if valid.any() else 0.0
    coverage = float(stock_w.loc[valid, "weight"].sum()) if valid.any() else 0.0
    total = equity_ret + cash_weight(weights) * cash_ret
    return total, coverage


def run_attribution(
    portfolio_weight: pd.DataFrame,
    portfolio_nav: pd.DataFrame,
    benchmark_weight: pd.DataFrame,
    benchmark_nav: pd.DataFrame,
    factor_exposure: pd.DataFrame,
    factors: Sequence[str],
    stock_return: Optional[pd.DataFrame] = None,
    factor_return: Optional[pd.DataFrame] = None,
    specific_return: Optional[pd.DataFrame] = None,
    add_intercept: bool = True,
    cash_return: float = 0.0,
    min_obs: int = 20,
    calendar: Optional[Sequence] = None,
) -> Dict[str, pd.DataFrame]:
    if stock_return is None and factor_return is None:
        raise ValueError("必须提供 stock_return 或 factor_return 之一，否则无法把超额收益分解到因子")

    p_w = normalize_daily_weights(portfolio_weight, "组合持仓")
    b_w = normalize_daily_weights(benchmark_weight, "基准持仓")
    expo = factor_exposure
    expo_dir = None
    if isinstance(factor_exposure, (str, os.PathLike)):
        expo_path = Path(factor_exposure)
        if expo_path.is_file():
            expo = pd.read_parquet(expo_path)
        elif (expo_path / "exposure.parquet").is_file():
            expo = pd.read_parquet(expo_path / "exposure.parquet")
        else:
            expo_dir = expo_path
            expo = None
    factors = list(factors)

    port_nav = portfolio_nav.copy()
    bench_nav = benchmark_nav.copy()
    port_nav["date"] = pd.to_datetime(port_nav["date"])
    bench_nav["date"] = pd.to_datetime(bench_nav["date"])
    nav = port_nav.merge(
        bench_nav[["date", "return"]].rename(columns={"return": "benchmark_return"}),
        on="date",
        how="inner",
    ).rename(columns={"return": "portfolio_return"})
    nav = nav.sort_values("date").reset_index(drop=True)
    if nav.empty:
        raise ValueError("组合收益与基准收益没有重叠日期")

    # T-1 必须按交易日历取前一个交易日。不能用各表日期的并集：
    # 某张表缺一天时，并集会把不相邻的两个交易日当成前后日。
    if calendar is None:
        calendar_dates = sorted(pd.to_datetime(nav["date"]).unique())
    else:
        calendar_dates = sorted(pd.to_datetime(list(calendar)).unique())
    if len(calendar_dates) < 2:
        raise ValueError("交易日历不足两个交易日，无法做 T 对 T-1 的归因")
    lag_to_today = next_trade_map(calendar_dates)

    stock_ret_map: Dict[pd.Timestamp, pd.Series] = {}
    stock_ret_wide = None
    if stock_return is not None:
        lower_cols = {str(c).strip().lower() for c in stock_return.columns}
        is_wide = not ({"code", "代码", "stock", "ticker", "symbol"} & lower_cols)
        if is_wide:
            stock_ret_wide = stock_return.copy()
            stock_ret_wide.index = pd.DatetimeIndex(pd.to_datetime(stock_ret_wide.index)).normalize()
            stock_ret_wide.columns = stock_ret_wide.columns.astype(str)
        else:
            long_ret = stock_return.copy()
            long_ret["date"] = pd.to_datetime(long_ret["date"])
            long_ret["code"] = long_ret["code"].astype(str)
            for date, grp in long_ret.groupby("date", sort=False):
                stock_ret_map[pd.Timestamp(date)] = grp.drop_duplicates("code").set_index("code")["return"]
            del long_ret

    given_factor_ret = None
    given_factor_cols: List[str] = []
    if factor_return is not None:
        given_factor_ret = factor_return.copy()
        given_factor_ret["date"] = pd.to_datetime(given_factor_ret["date"])
        given_factor_ret = given_factor_ret.set_index("date")
        given_factor_cols = [c for c in factor_return.columns if c != "date"]

    given_specific = None
    if specific_return is not None:
        given_specific = specific_return.copy()
        lower_cols = {str(c).strip().lower() for c in given_specific.columns}
        is_wide = not ({"code", "代码", "stock", "ticker", "symbol"} & lower_cols)
        if is_wide:
            if "date" in given_specific.columns:
                given_specific["date"] = pd.to_datetime(given_specific["date"])
                given_specific = given_specific.set_index("date")
            given_specific.index = pd.DatetimeIndex(pd.to_datetime(given_specific.index)).normalize()
            given_specific.columns = given_specific.columns.astype(str)
        else:
            given_specific["date"] = pd.to_datetime(given_specific["date"])
            given_specific["code"] = given_specific["code"].astype(str)
            given_specific = given_specific.pivot_table(
                index="date", columns="code", values="specific", aggfunc="last"
            )
            given_specific.index = pd.DatetimeIndex(pd.to_datetime(given_specific.index)).normalize()

    daily_rows = []
    factor_rows = []

    nav_by_date = nav.set_index("date")
    p_by_date = {
        pd.Timestamp(date): grp.loc[:, ["code", "weight"]].reset_index(drop=True)
        for date, grp in p_w.groupby("date", sort=False)
    }
    b_by_date = {
        pd.Timestamp(date): grp.loc[:, ["code", "weight"]].reset_index(drop=True)
        for date, grp in b_w.groupby("date", sort=False)
    }
    del p_w, b_w
    if expo_dir is None:
        expo = expo.copy()
        expo["date"] = pd.to_datetime(expo["date"])
        expo_by_date = {
            pd.Timestamp(date): grp.drop_duplicates("code")
            for date, grp in expo.groupby("date", sort=False)
        }
        expo_dates = set(expo_by_date)
        del expo
    else:
        expo_by_date = None
        expo_dates = {pd.Timestamp(path.stem) for path in expo_dir.glob("*.parquet")}

    n_done = 0
    for lag_date, today in lag_to_today.items():
        today_ts = pd.Timestamp(today)
        lag_ts = pd.Timestamp(lag_date)
        if today_ts not in nav_by_date.index:
            continue
        if lag_ts not in p_by_date or lag_ts not in b_by_date or lag_ts not in expo_dates:
            warnings.warn(
                f"{today_ts.strftime('%Y-%m-%d')} 缺少 T-1 持仓或暴露，已跳过",
                RuntimeWarning,
            )
            continue

        p_hold = p_by_date[lag_ts]
        b_hold = b_by_date[lag_ts]
        if expo_dir is None:
            x_lag = expo_by_date[lag_ts]
        else:
            x_lag = pd.read_parquet(expo_dir / f"{lag_ts.date()}.parquet").drop_duplicates("code")
            x_lag["code"] = x_lag["code"].astype(str)

        rp = float(nav_by_date.loc[today_ts, "portfolio_return"])
        rb = float(nav_by_date.loc[today_ts, "benchmark_return"])
        excess = rp - rb

        if stock_ret_wide is not None:
            if today_ts in stock_ret_wide.index:
                row = pd.to_numeric(stock_ret_wide.loc[today_ts], errors="coerce")
                stock_ret = row[np.isfinite(row.to_numpy(dtype=float))]
            else:
                stock_ret = pd.Series(dtype=float)
        else:
            stock_ret = stock_ret_map.get(today_ts, pd.Series(dtype=float))
        n_reg = 0
        specific = pd.Series(dtype=float)
        used_given_factor = False

        if given_factor_ret is not None and pd.Timestamp(today) in given_factor_ret.index:
            row = given_factor_ret.loc[pd.Timestamp(today)]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            cols = []
            vals = []
            if add_intercept:
                if MARKET_FACTOR in given_factor_cols:
                    cols.append(MARKET_FACTOR)
                    vals.append(float(row[MARKET_FACTOR]))
                elif COUNTRY_FACTOR in given_factor_cols:
                    cols.append(MARKET_FACTOR)
                    vals.append(float(row[COUNTRY_FACTOR]))
                else:
                    cols.append(MARKET_FACTOR)
                    vals.append(0.0)
            for fac in factors:
                if fac not in given_factor_cols:
                    raise ValueError(f"factor_return 缺少因子列 {fac}")
                cols.append(fac)
                vals.append(float(row[fac]) if pd.notna(row[fac]) else np.nan)
            f_ret = pd.Series(vals, index=cols)
            used_given_factor = True
            if f_ret.isna().all():
                warnings.warn(
                    f"{pd.Timestamp(today).strftime('%Y-%m-%d')} 给定因子收益全部缺失，已跳过",
                    RuntimeWarning,
                )
                continue
            if given_specific is not None and today_ts in given_specific.index:
                specific = pd.to_numeric(given_specific.loc[today_ts], errors="coerce")
                n_reg = int(np.isfinite(specific.to_numpy(dtype=float)).sum())
            elif not stock_ret.empty:
                # 已有因子收益时不再重估，只用同一组因子收益回算特质收益。
                specific = _specific_from_given_factor(
                    stock_ret, x_lag, f_ret, factors, add_intercept
                )
                n_reg = int(specific.notna().sum())
        else:
            if stock_ret.empty:
                warnings.warn(
                    f"{pd.Timestamp(today).strftime('%Y-%m-%d')} 既无因子收益也无个股收益，已跳过",
                    RuntimeWarning,
                )
                continue
            f_ret, specific, n_reg = estimate_factor_return_one_day(
                stock_ret, x_lag, factors, add_intercept=add_intercept, min_obs=min_obs
            )
            if f_ret.isna().all():
                warnings.warn(
                    f"{pd.Timestamp(today).strftime('%Y-%m-%d')} 截面回归样本不足（n={n_reg}），已跳过",
                    RuntimeWarning,
                )
                continue

        p_expo = weighted_factor_exposure(p_hold, x_lag, factors)
        b_expo = weighted_factor_exposure(b_hold, x_lag, factors)
        active_expo = {fac: float(p_expo[fac] - b_expo[fac]) for fac in factors}

        p_cash = cash_weight(p_hold)
        b_cash = cash_weight(b_hold)
        cash_contrib = (p_cash - b_cash) * cash_return

        factor_contrib = {}
        if add_intercept:
            # 现金没有市场暴露。截距贡献 = 主动权益仓位 * 市场因子收益
            active_equity = (1.0 - p_cash) - (1.0 - b_cash)
            # 更精确：用有暴露覆盖的权益权重
            active_equity = float(p_expo["_exposure_coverage"] - b_expo["_exposure_coverage"])
            market_ret = float(f_ret.get(MARKET_FACTOR, 0.0))
            factor_contrib[MARKET_FACTOR] = active_equity * (market_ret if np.isfinite(market_ret) else 0.0)
        for fac in factors:
            fac_ret = float(f_ret[fac]) if fac in f_ret.index else np.nan
            if not np.isfinite(fac_ret):
                # 当天没有这个行业时，风险模型不会给出该行业收益；暴露为 0 则贡献记 0。
                fac_ret = 0.0 if abs(active_expo[fac]) < 1e-12 else np.nan
            factor_contrib[fac] = active_expo[fac] * fac_ret

        if not stock_ret.empty:
            p_spec, _ = portfolio_specific_return(
                p_hold, specific, stock_ret, f_ret, x_lag, factors, add_intercept
            )
            b_spec, _ = portfolio_specific_return(
                b_hold, specific, stock_ret, f_ret, x_lag, factors, add_intercept
            )
            specific_contrib = p_spec - b_spec
            p_recon, p_cov = reconstruct_return(p_hold, stock_ret, cash_return)
            b_recon, b_cov = reconstruct_return(b_hold, stock_ret, cash_return)
        else:
            specific_contrib = np.nan
            p_recon, p_cov = np.nan, np.nan
            b_recon, b_cov = np.nan, np.nan

        attributed = float(sum(factor_contrib.values()) + cash_contrib)
        if np.isfinite(specific_contrib):
            attributed += float(specific_contrib)
            unexplained = excess - attributed
        else:
            # 没有个股收益时，特质 = 超额 - 因子贡献 - 现金贡献
            specific_contrib = excess - attributed
            attributed = excess
            unexplained = 0.0

        daily_rows.append(
            {
                "date": today_ts,
                "lag_date": lag_ts,
                "portfolio_return": rp,
                "benchmark_return": rb,
                "excess_return": excess,
                "portfolio_cash_weight_lag": p_cash,
                "benchmark_cash_weight_lag": b_cash,
                "portfolio_recon_return": p_recon,
                "benchmark_recon_return": b_recon,
                "portfolio_return_coverage": p_cov,
                "benchmark_return_coverage": b_cov,
                "specific_contrib": specific_contrib,
                "cash_contrib": cash_contrib,
                "unexplained": unexplained,
                "n_regression": n_reg,
                "used_given_factor_return": used_given_factor,
                "total_asset": float(nav_by_date.loc[today_ts, "total_asset"])
                if "total_asset" in nav_by_date.columns
                else np.nan,
            }
        )
        n_done += 1
        if n_done == 1 or n_done % 200 == 0:
            print(f"归因进度 {n_done} 日，当前 {today_ts.strftime('%Y-%m-%d')}", flush=True)

        for fac, contrib in factor_contrib.items():
            if fac == MARKET_FACTOR:
                p_x = float(p_expo["_exposure_coverage"])
                b_x = float(b_expo["_exposure_coverage"])
                a_x = p_x - b_x
            else:
                p_x = float(p_expo[fac])
                b_x = float(b_expo[fac])
                a_x = float(active_expo[fac])
            factor_rows.append(
                {
                    "date": today_ts,
                    "lag_date": lag_ts,
                    "factor": fac,
                    "portfolio_exposure_lag": p_x,
                    "benchmark_exposure_lag": b_x,
                    "active_exposure_lag": a_x,
                    "factor_return": float(f_ret[fac]) if fac in f_ret.index and np.isfinite(f_ret[fac]) else 0.0,
                    "contrib": contrib,
                }
            )

    if not daily_rows:
        raise ValueError("没有可归因的交易日。请确认收益日期晚于首日持仓/暴露日期，且 T-1 数据齐全。")

    daily = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
    factor_daily = pd.DataFrame(factor_rows).sort_values(["date", "factor"]).reset_index(drop=True)
    period_summary, period_detail = summarize_period(daily, factor_daily, add_intercept, factors)
    return {
        "daily_attribution": daily,
        "daily_factor_attribution": factor_daily,
        "period_attribution": period_summary,
        "period_factor_attribution": period_detail,
    }


def _specific_from_given_factor(
    stock_ret: pd.Series,
    exposure: pd.DataFrame,
    factor_ret: pd.Series,
    factors: Sequence[str],
    add_intercept: bool,
) -> pd.Series:
    df = exposure.merge(stock_ret.rename("return"), left_on="code", right_index=True, how="inner")
    df = df.dropna(subset=["return"] + list(factors))
    if df.empty:
        return pd.Series(dtype=float)
    fitted = np.zeros(len(df))
    if add_intercept and MARKET_FACTOR in factor_ret.index:
        fitted = fitted + float(factor_ret[MARKET_FACTOR])
    fitted = fitted + df[list(factors)].to_numpy(dtype=float) @ factor_ret[list(factors)].to_numpy(dtype=float)
    resid = df["return"].to_numpy(dtype=float) - fitted
    return pd.Series(resid, index=df["code"].values)


def summarize_period(
    daily: pd.DataFrame,
    factor_daily: pd.DataFrame,
    add_intercept: bool,
    factors: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rp = daily["portfolio_return"].to_numpy(dtype=float)
    rb = daily["benchmark_return"].to_numpy(dtype=float)
    port_cum = float(np.prod(1.0 + rp) - 1.0)
    bench_cum = float(np.prod(1.0 + rb) - 1.0)
    # 几何超额：两边各自连乘成净值，最后相除。
    excess_geom = (1.0 + port_cum) / (1.0 + bench_cum) - 1.0
    excess_linked = port_cum - bench_cum
    excess_arith = float(daily["excess_return"].sum())

    k_t = np.array([carino_k(float(a), float(b)) for a, b in zip(rp, rb)], dtype=float)
    k_period = carino_k(port_cum, bench_cum)
    link = k_t / k_period

    factor_daily = factor_daily.copy()
    factor_daily["link_coef"] = factor_daily["date"].map(
        dict(zip(daily["date"], link))
    )
    factor_daily["linked_contrib"] = factor_daily["contrib"] * factor_daily["link_coef"]

    detail_rows = []
    factor_order = []
    if add_intercept:
        factor_order.append(MARKET_FACTOR)
    for fac in factors:
        if fac not in factor_order:
            factor_order.append(fac)
    for fac in factor_daily["factor"].unique():
        if fac not in factor_order:
            factor_order.append(fac)

    for fac in factor_order:
        sub = factor_daily.loc[factor_daily["factor"] == fac]
        detail_rows.append(
            {
                "item": fac,
                "item_cn": "市场/截距" if fac == MARKET_FACTOR else ("国家因子" if fac == COUNTRY_FACTOR else fac),
                "avg_portfolio_exposure_lag": float(sub["portfolio_exposure_lag"].mean()),
                "avg_benchmark_exposure_lag": float(sub["benchmark_exposure_lag"].mean()),
                "avg_active_exposure_lag": float(sub["active_exposure_lag"].mean()),
                "factor_return_sum": float(sub["factor_return"].sum()),
                "factor_return_cum": float(np.prod(1.0 + sub["factor_return"].to_numpy(dtype=float)) - 1.0),
                "contrib_arith_sum": float(sub["contrib"].sum()),
                "contrib_linked": float(sub["linked_contrib"].sum()),
            }
        )

    spec_linked = float((daily["specific_contrib"] * link).sum())
    cash_linked = float((daily["cash_contrib"] * link).sum())
    unexp_linked = float((daily["unexplained"] * link).sum())

    detail_rows.extend(
        [
            {
                "item": SPECIFIC_ITEM,
                "item_cn": "特质收益",
                "avg_portfolio_exposure_lag": np.nan,
                "avg_benchmark_exposure_lag": np.nan,
                "avg_active_exposure_lag": np.nan,
                "factor_return_sum": np.nan,
                "factor_return_cum": np.nan,
                "contrib_arith_sum": float(daily["specific_contrib"].sum()),
                "contrib_linked": spec_linked,
            },
            {
                "item": CASH_ITEM,
                "item_cn": "现金",
                "avg_portfolio_exposure_lag": float(daily["portfolio_cash_weight_lag"].mean()),
                "avg_benchmark_exposure_lag": float(daily["benchmark_cash_weight_lag"].mean()),
                "avg_active_exposure_lag": float(
                    (daily["portfolio_cash_weight_lag"] - daily["benchmark_cash_weight_lag"]).mean()
                ),
                "factor_return_sum": np.nan,
                "factor_return_cum": np.nan,
                "contrib_arith_sum": float(daily["cash_contrib"].sum()),
                "contrib_linked": cash_linked,
            },
            {
                "item": UNEXPLAINED_ITEM,
                "item_cn": "未解释残差",
                "avg_portfolio_exposure_lag": np.nan,
                "avg_benchmark_exposure_lag": np.nan,
                "avg_active_exposure_lag": np.nan,
                "factor_return_sum": np.nan,
                "factor_return_cum": np.nan,
                "contrib_arith_sum": float(daily["unexplained"].sum()),
                "contrib_linked": unexp_linked,
            },
        ]
    )
    detail = pd.DataFrame(detail_rows)
    linked_sum = float(detail["contrib_linked"].sum())
    arith_sum = float(detail["contrib_arith_sum"].sum())

    start_date = pd.Timestamp(daily["lag_date"].iloc[0]).strftime("%Y-%m-%d")
    first_attr_date = pd.Timestamp(daily["date"].iloc[0]).strftime("%Y-%m-%d")
    end_date = pd.Timestamp(daily["date"].iloc[-1]).strftime("%Y-%m-%d")
    n_days = int(len(daily))
    last_asset = daily["total_asset"].iloc[-1]
    first_asset = daily["total_asset"].iloc[0]

    summary_items = [
        ("holding_start_weight_date", "持仓起始日(T-1)", start_date),
        ("attribution_start_date", "归因起始日(T)", first_attr_date),
        ("attribution_end_date", "归因结束日", end_date),
        ("n_days", "归因交易日数", n_days),
        ("portfolio_cum_return", "组合累计收益", port_cum),
        ("benchmark_cum_return", "基准累计收益", bench_cum),
        ("excess_cum_return", "累计超额收益(几何)", excess_geom),
        ("excess_linked_return", "累计超额收益(链接目标)", excess_linked),
        ("excess_arith_sum", "累计超额收益(算术加总)", excess_arith),
        ("linked_contrib_sum", "链接后贡献合计", linked_sum),
        ("arith_contrib_sum", "算术贡献合计", arith_sum),
        ("link_gap", "链接后贡献与链接目标之差", linked_sum - excess_linked),
        ("first_total_asset", "归因首日总资产", first_asset),
        ("last_total_asset", "归因末日总资产", last_asset),
    ]
    for _, row in detail.iterrows():
        summary_items.append(
            (f"contrib_{row['item']}", f"{row['item_cn']}贡献", float(row["contrib_linked"]))
        )

    summary = pd.DataFrame(summary_items, columns=["item", "item_cn", "value"])
    return summary, detail


def load_inputs(data_dir: str) -> Dict[str, object]:
    paths = {
        "portfolio_weight": os.path.join(data_dir, "portfolio_weight.csv"),
        "portfolio_nav": os.path.join(data_dir, "portfolio_nav.csv"),
        "benchmark_weight": os.path.join(data_dir, "benchmark_weight.csv"),
        "benchmark_nav": os.path.join(data_dir, "benchmark_nav.csv"),
        "factor_exposure": os.path.join(data_dir, "factor_exposure.csv"),
        "stock_return": os.path.join(data_dir, "stock_return.csv"),
        "factor_return": os.path.join(data_dir, "factor_return.csv"),
    }
    required = [
        "portfolio_weight",
        "portfolio_nav",
        "benchmark_weight",
        "benchmark_nav",
        "factor_exposure",
    ]
    for key in required:
        if not os.path.isfile(paths[key]):
            raise FileNotFoundError(f"缺少必要输入文件: {paths[key]}")

    p_nav = standardize_nav_table(read_csv(paths["portfolio_nav"]), "portfolio_nav", need_asset=True)
    b_nav = standardize_nav_table(read_csv(paths["benchmark_nav"]), "benchmark_nav", need_asset=False)
    p_w = fill_weights_from_asset(
        standardize_weight_table(read_csv(paths["portfolio_weight"]), "portfolio_weight"),
        p_nav,
        "portfolio_weight",
    )
    b_w_raw = standardize_weight_table(read_csv(paths["benchmark_weight"]), "benchmark_weight")
    if "weight" not in b_w_raw.columns:
        if "total_asset" in b_nav.columns:
            b_w = fill_weights_from_asset(b_w_raw, b_nav, "benchmark_weight")
        else:
            # 基准没有总资产时，按当日市值占比
            tmp = b_w_raw.copy()
            tmp["weight"] = tmp.groupby("date")["market_value"].transform(lambda s: s / s.sum())
            b_w = tmp[["date", "code", "weight"]]
    else:
        b_w = b_w_raw

    expo, factors = standardize_exposure_table(read_csv(paths["factor_exposure"]))

    stock_ret = None
    if os.path.isfile(paths["stock_return"]):
        stock_ret = standardize_stock_return(read_csv(paths["stock_return"]))
    factor_ret = None
    if os.path.isfile(paths["factor_return"]):
        factor_ret, _ = standardize_factor_return(read_csv(paths["factor_return"]))
    if stock_ret is None and factor_ret is None:
        raise FileNotFoundError(
            "缺少 stock_return.csv 与 factor_return.csv。至少提供其中一个，用于估计或读取因子收益。"
        )

    return {
        "portfolio_weight": p_w,
        "portfolio_nav": p_nav,
        "benchmark_weight": b_w,
        "benchmark_nav": b_nav,
        "factor_exposure": expo,
        "factors": factors,
        "stock_return": stock_ret,
        "factor_return": factor_ret,
    }


def save_outputs(result: Dict[str, pd.DataFrame], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    mapping = {
        "period_attribution.csv": result["period_attribution"],
        "period_factor_attribution.csv": result["period_factor_attribution"],
        "daily_attribution.csv": result["daily_attribution"],
        "daily_factor_attribution.csv": result["daily_factor_attribution"],
    }
    for filename, df in mapping.items():
        path = os.path.join(output_dir, filename)
        out = df.copy()
        for col in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[col]):
                out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
        out.to_csv(path, index=False, encoding="utf-8-sig")


def make_sample_data(data_dir: str, n_stocks: int = 30, n_days: int = 40, seed: int = 7) -> None:
    """生成一套内部一致的示例数据，便于直接跑通。"""
    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)

    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    factors = ["size", "beta", "momentum", "volatility", "value", "liquidity"]

    true_factor_ret = {
        "market": rng.normal(0.0004, 0.008, size=n_days),
        "size": rng.normal(0.0001, 0.003, size=n_days),
        "beta": rng.normal(0.0000, 0.003, size=n_days),
        "momentum": rng.normal(0.0002, 0.003, size=n_days),
        "volatility": rng.normal(-0.0001, 0.003, size=n_days),
        "value": rng.normal(0.0001, 0.0025, size=n_days),
        "liquidity": rng.normal(0.0000, 0.002, size=n_days),
    }

    expo_rows = []
    stock_rows = []
    cap0 = rng.uniform(5e9, 8e10, size=n_stocks)
    expo_state = {fac: rng.normal(0.0, 1.0, size=n_stocks) for fac in factors}

    for t, date in enumerate(dates):
        for fac in factors:
            expo_state[fac] = 0.92 * expo_state[fac] + rng.normal(0.0, 0.25, size=n_stocks)
            expo_state[fac] = (expo_state[fac] - expo_state[fac].mean()) / (expo_state[fac].std() + EPS)
        cap = cap0 * (1.0 + rng.normal(0.0, 0.01, size=n_stocks))
        for i, code in enumerate(codes):
            row = {"date": date, "code": code, "market_cap": cap[i]}
            for fac in factors:
                row[fac] = float(expo_state[fac][i])
            expo_rows.append(row)

        if t == 0:
            continue
        # T 日收益由 T-1 暴露生成
        prev = expo_rows[(t - 1) * n_stocks : t * n_stocks]
        for i, code in enumerate(codes):
            r = true_factor_ret["market"][t]
            for fac in factors:
                r += prev[i][fac] * true_factor_ret[fac][t]
            r += float(rng.normal(0.0, 0.012))
            stock_rows.append({"date": date, "code": code, "return": r})

    exposure = pd.DataFrame(expo_rows)
    stock_return = pd.DataFrame(stock_rows)
    stock_ret_wide = stock_return.pivot(index="date", columns="code", values="return")

    # 基准：偏大盘、低现金；组合：主动偏离 + 5% 现金
    bench_raw = np.clip(cap0 / cap0.sum() + rng.normal(0, 0.002, size=n_stocks), 0.001, None)
    bench_w0 = bench_raw / bench_raw.sum()
    port_raw = np.clip(bench_w0 + rng.normal(0, 0.01, size=n_stocks), 0.0, None)
    port_raw = port_raw / port_raw.sum() * 0.95

    p_weight_rows = []
    b_weight_rows = []
    p_nav_rows = []
    b_nav_rows = []
    p_asset = 100_000_000.0
    b_level = 1.0

    p_w = port_raw.copy()
    b_w = bench_w0.copy()
    prev_p = p_w.copy()
    prev_b = b_w.copy()

    for t, date in enumerate(dates):
        # 权重缓慢漂移
        if t > 0:
            p_w = np.clip(p_w * (1.0 + rng.normal(0, 0.03, size=n_stocks)), 0.0, None)
            p_w = p_w / p_w.sum() * 0.95
            b_w = np.clip(b_w * (1.0 + rng.normal(0, 0.01, size=n_stocks)), 0.0005, None)
            b_w = b_w / b_w.sum()

        for i, code in enumerate(codes):
            p_weight_rows.append({"date": date, "code": code, "weight": float(p_w[i])})
            b_weight_rows.append({"date": date, "code": code, "weight": float(b_w[i])})
        p_weight_rows.append({"date": date, "code": "CASH", "weight": 0.05})
        b_weight_rows.append({"date": date, "code": "CASH", "weight": 0.0})

        if t == 0:
            p_nav_rows.append({"date": date, "total_asset": p_asset, "return": 0.0})
            b_nav_rows.append({"date": date, "return": 0.0})
            prev_p = p_w.copy()
            prev_b = b_w.copy()
            continue

        rets = stock_ret_wide.loc[date, codes].to_numpy(dtype=float)
        p_ret = float(np.dot(prev_p, rets))  # 现金收益为 0
        b_ret = float(np.dot(prev_b, rets))
        p_asset *= 1.0 + p_ret
        b_level *= 1.0 + b_ret
        p_nav_rows.append({"date": date, "total_asset": p_asset, "return": p_ret})
        b_nav_rows.append({"date": date, "return": b_ret})
        prev_p = p_w.copy()
        prev_b = b_w.copy()

    pd.DataFrame(p_weight_rows).to_csv(os.path.join(data_dir, "portfolio_weight.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(p_nav_rows).to_csv(os.path.join(data_dir, "portfolio_nav.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(b_weight_rows).to_csv(os.path.join(data_dir, "benchmark_weight.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(b_nav_rows).to_csv(os.path.join(data_dir, "benchmark_nav.csv"), index=False, encoding="utf-8-sig")
    exposure.to_csv(os.path.join(data_dir, "factor_exposure.csv"), index=False, encoding="utf-8-sig")
    stock_return.to_csv(os.path.join(data_dir, "stock_return.csv"), index=False, encoding="utf-8-sig")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多因子收益归因：T日超额收益相对T-1因子暴露")
    parser.add_argument("--data_dir", default="data", help="输入数据目录，默认 ./data")
    parser.add_argument("--output_dir", default="output", help="输出目录，默认 ./output")
    parser.add_argument("--cash_return", type=float, default=0.0, help="现金日收益率，默认 0")
    parser.add_argument("--min_obs", type=int, default=20, help="截面回归最少股票数，默认 20")
    parser.add_argument("--no_intercept", action="store_true", help="截面回归不加市场截距")
    parser.add_argument("--make_sample", action="store_true", help="生成示例数据到 data_dir 后退出")
    parser.add_argument("--demo", action="store_true", help="生成示例数据并立即完成归因")
    return parser.parse_args(argv)


def format_pct(x: object) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return ""
    return f"{v * 100:.4f}%"


def print_period_report(result: Dict[str, pd.DataFrame]) -> None:
    summary = result["period_attribution"]
    detail = result["period_factor_attribution"]
    lookup = {row.item: row.value for row in summary.itertuples(index=False)}

    print("=" * 64)
    print("总持仓期收益归因")
    print("=" * 64)
    print(f"持仓起始日(T-1) : {lookup['holding_start_weight_date']}")
    print(f"归因区间         : {lookup['attribution_start_date']}  ->  {lookup['attribution_end_date']}")
    print(f"归因交易日数     : {lookup['n_days']}")
    print(f"组合累计收益     : {format_pct(lookup['portfolio_cum_return'])}")
    print(f"基准累计收益     : {format_pct(lookup['benchmark_cum_return'])}")
    print(f"累计超额收益     : {format_pct(lookup['excess_cum_return'])}")
    print("-" * 64)
    print(f"{'项目':<16}{'平均主动暴露':>14}{'贡献':>14}")
    for row in detail.itertuples(index=False):
        expo = "" if pd.isna(row.avg_active_exposure_lag) else f"{row.avg_active_exposure_lag: .4f}"
        print(f"{row.item_cn:<16}{expo:>14}{format_pct(row.contrib_linked):>14}")
    print("-" * 64)
    print(f"{'合计':<16}{'':>14}{format_pct(lookup['linked_contrib_sum']):>14}")
    print("=" * 64)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    data_dir = os.path.abspath(args.data_dir)
    output_dir = os.path.abspath(args.output_dir)

    if args.make_sample:
        make_sample_data(data_dir)
        print(f"示例数据已写入: {data_dir}")
        return 0

    if args.demo:
        make_sample_data(data_dir)
        print(f"示例数据已写入: {data_dir}")

    inputs = load_inputs(data_dir)
    result = run_attribution(
        portfolio_weight=inputs["portfolio_weight"],  # type: ignore[arg-type]
        portfolio_nav=inputs["portfolio_nav"],  # type: ignore[arg-type]
        benchmark_weight=inputs["benchmark_weight"],  # type: ignore[arg-type]
        benchmark_nav=inputs["benchmark_nav"],  # type: ignore[arg-type]
        factor_exposure=inputs["factor_exposure"],  # type: ignore[arg-type]
        factors=inputs["factors"],  # type: ignore[arg-type]
        stock_return=inputs["stock_return"],  # type: ignore[arg-type]
        factor_return=inputs["factor_return"],  # type: ignore[arg-type]
        add_intercept=not args.no_intercept,
        cash_return=args.cash_return,
        min_obs=args.min_obs,
    )
    save_outputs(result, output_dir)
    print_period_report(result)
    print(f"结果已写入: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"归因失败: {exc}", file=sys.stderr)
        sys.exit(1)
