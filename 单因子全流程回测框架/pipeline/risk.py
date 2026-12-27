# -*- coding: utf-8 -*-
"""调仓日风险模型。默认用行业 + 对数市值的简化模型；可选 CNE5 或外部给定。

日度因子收益与组合优化使用同一套截面回归：第 t 日超额收益对第 t-1 日收盘
暴露做市值平方根加权最小二乘，行业因子收益满足市值加权和为 0。CNE5 回归
直接使用构造阶段的风格暴露和补全标记，回归前不再二次填补。样本第一天
没有前一日暴露，这一天不做回归。日度因子收益和特质收益按交易日缓存，并可
写入磁盘，避免换仓窗口重叠时重复回归。调仓日先按 USE4 用 EM 算法填补同一天
里只缺失部分因子的收益，再估计协方差和特异风险：EWMA、Newey-West、特征因子
调整、收缩和体制调整，都由截至当日的缓存收益完成。算好的调仓日因子协方差和
特异方差也可以写入同一缓存目录，之后直接读取。
"""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pipeline.align import industry_on
from pipeline.config import PipelineConfig
from pipeline.imports import cne5_mod, volatility_mod
from pipeline.schema import MarketData

CACHE_VERSION = "constrained_wls_v4"
MOMENT_CACHE_VERSION = "use4_moment_v1"
INDUSTRY_SUM_TOL = 1e-6
_DAILY_CACHE: dict[tuple, "DailyRiskReturns"] = {}
_MOMENT_CACHE: dict[tuple, "RiskMomentCache"] = {}
_INDUSTRY_NAME_CACHE: dict[int, list[str]] = {}


@dataclass
class DailyRiskReturns:
    model: str
    fingerprint: str
    factor_returns: pd.DataFrame
    specific_returns: pd.DataFrame


@dataclass
class RiskMomentCache:
    model: str
    fingerprint: str
    factor_names: list[str]
    codes: pd.Index
    covariance: dict
    specific_variance: pd.DataFrame


def _sample_industry_names(data: MarketData) -> list[str]:
    key = id(data.industry)
    cached = _INDUSTRY_NAME_CACHE.get(key)
    if cached is not None:
        return cached
    industry = data.industry
    names = set()
    if isinstance(industry, pd.Series):
        columns = [industry]
    else:
        columns = [industry[col] for col in industry.columns]
    for series in columns:
        for value in series.dropna().unique():
            text = str(value)
            if text not in {"", "nan", "None", "<NA>"}:
                names.add(text)
    names = sorted(names)
    _INDUSTRY_NAME_CACHE[key] = names
    return names


def _industry_matrix(
    industry: pd.Series,
    codes: pd.Index,
    names: Optional[list[str]] = None,
    missing_as_nan: bool = False,
) -> tuple[np.ndarray, list[str]]:
    if names is None:
        names = sorted({str(x) for x in industry.dropna().unique()})
    fill = np.nan if missing_as_nan else 0.0
    mat = np.full((len(codes), len(names)), fill, dtype=float)
    name_to_i = {n: i for i, n in enumerate(names)}
    for j, code in enumerate(codes):
        name = industry.get(code)
        if pd.isna(name) or str(name) not in name_to_i:
            continue
        mat[j, :] = 0.0
        mat[j, name_to_i[str(name)]] = 1.0
    return mat, names


def _size_exposure(cap: pd.Series) -> np.ndarray:
    log_cap = np.log(cap.where(cap > 0))
    std = log_cap.std(ddof=1)
    size = (log_cap - log_cap.mean()) / (std if std else 1.0)
    return size.to_numpy(dtype=float)


def _flag_mask(panel, calendar, codes) -> np.ndarray:
    if panel is None:
        return np.zeros((len(calendar), len(codes)), dtype=bool)
    frame = panel.reindex(index=calendar, columns=codes)
    values = frame.to_numpy()
    if values.dtype == bool:
        return values
    numeric = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return np.isfinite(numeric) & (numeric > 0)


def _risk_free_series(data: MarketData) -> pd.Series:
    if data.risk_free is None:
        return pd.Series(0.0, index=data.calendar, dtype=float)
    return pd.to_numeric(pd.Series(data.risk_free).reindex(data.calendar), errors="coerce")


def excess_return_panel(data: MarketData) -> pd.DataFrame:
    returns = data.returns.reindex(index=data.calendar, columns=data.codes).apply(pd.to_numeric, errors="coerce")
    rf = _risk_free_series(data)
    return returns.sub(rf, axis=0)


def _impute_styles(styles: np.ndarray, industry: np.ndarray, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    filled = np.array(styles, dtype=float, copy=True)
    imputed_any = np.zeros(filled.shape[0], dtype=bool)
    if filled.size == 0:
        return filled, imputed_any
    if filled.ndim == 1:
        filled = filled.reshape(-1, 1)
    universe = np.ones(filled.shape[0], dtype=bool)
    impute_style = cne5_mod()._impute_style
    for column in range(filled.shape[1]):
        score = filled[:, column]
        was_missing = ~np.isfinite(score)
        imputed = impute_style(score, industry, cap, universe)
        filled[:, column] = imputed
        imputed_any |= was_missing & np.isfinite(imputed)
    return filled, imputed_any


def _invalidate_incomplete_exposure(industry: np.ndarray, styles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    industry_ok = np.all(np.isfinite(industry), axis=1) & (np.abs(industry.sum(axis=1) - 1.0) <= INDUSTRY_SUM_TOL)
    styles_ok = np.all(np.isfinite(styles), axis=1) if styles.size else np.ones(industry.shape[0], dtype=bool)
    bad = ~(industry_ok & styles_ok)
    if bad.any():
        industry = industry.copy()
        styles = styles.copy()
        industry[bad] = np.nan
        if styles.size:
            styles[bad] = np.nan
    return industry, styles


def _factor_names(industry_names: list[str], style_names: list[str]) -> list[str]:
    return ["country"] + [f"ind_{n}" for n in industry_names] + list(style_names)


def _hash_frame(obj) -> str:
    if obj is None:
        return "none"
    if isinstance(obj, pd.Series):
        hashed = pd.util.hash_pandas_object(obj.astype(str), index=True)
        return hashlib.md5(hashed.to_numpy().tobytes()).hexdigest()
    frame = obj
    if isinstance(frame, pd.DataFrame) and any(dtype == object or str(dtype) == "string" for dtype in frame.dtypes):
        hashed = pd.util.hash_pandas_object(frame.astype(str), index=True)
    else:
        hashed = pd.util.hash_pandas_object(frame, index=True)
    return hashlib.md5(hashed.to_numpy().tobytes()).hexdigest()


def _fingerprint(
    data: MarketData,
    model: str,
    style_names: list[str],
    styles=None,
    min_obs: Optional[int] = None,
) -> str:
    payload = {
        "version": CACHE_VERSION,
        "model": model,
        "styles": list(style_names),
        "min_obs": None if min_obs is None else int(min_obs),
        "calendar": [str(pd.Timestamp(data.calendar[0]).date()), str(pd.Timestamp(data.calendar[-1]).date()), int(len(data.calendar))],
        "codes": hashlib.md5(",".join(map(str, data.codes)).encode("utf-8")).hexdigest(),
        "returns": _hash_frame(data.returns.reindex(index=data.calendar, columns=data.codes)),
        "industry": _hash_frame(data.industry),
        "market_cap": _hash_frame(data.market_cap.reindex(index=data.calendar, columns=data.codes)),
        "risk_free": _hash_frame(_risk_free_series(data)),
        "suspended": _hash_frame(None if data.suspended is None else data.suspended.reindex(index=data.calendar, columns=data.codes)),
        "is_st": _hash_frame(None if data.is_st is None else data.is_st.reindex(index=data.calendar, columns=data.codes)),
        "turnover": _hash_frame(None if data.turnover is None else data.turnover.reindex(index=data.calendar, columns=data.codes)),
        "listing_days": _hash_frame(
            None if data.listing_days is None else data.listing_days.reindex(index=data.calendar, columns=data.codes)
        ),
    }
    # 已有 data/cne5 风格暴露时，风险回归直接读这些暴露，不再用成交量和股本现算流动性。
    if not data.cne5_styles:
        payload["volume"] = _hash_frame(
            None if data.volume is None else data.volume.reindex(index=data.calendar, columns=data.codes)
        )
        payload["shares_outstanding"] = _hash_frame(
            None if data.shares_outstanding is None else data.shares_outstanding.reindex(index=data.calendar, columns=data.codes)
        )
    descriptors = data.fundamental_descriptors or {}
    for name in sorted(descriptors):
        payload[f"field:{name}"] = _hash_frame(descriptors[name])
    if styles is not None:
        for name in style_names:
            payload[f"style:{name}"] = _hash_frame(styles.panels.get(name))
        if getattr(styles, "imputed", None) is not None:
            payload["style_imputed"] = _hash_frame(styles.imputed)
    elif data.cne5_styles:
        for name in style_names:
            payload[f"style:{name}"] = _hash_frame(data.cne5_styles.get(name))
        if data.cne5_styles.get("imputed") is not None:
            payload["style_imputed"] = _hash_frame(data.cne5_styles.get("imputed"))
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _cache_dir(data: MarketData, config: PipelineConfig) -> Optional[Path]:
    if config.risk_cache_dir:
        return Path(config.risk_cache_dir)
    if getattr(data, "risk_cache_dir", None):
        return Path(data.risk_cache_dir)
    return None


def _cache_paths(folder: Path, model: str) -> tuple[Path, Path, Path]:
    return (
        folder / f"{model}_meta.json",
        folder / f"{model}_factor_returns.parquet",
        folder / f"{model}_specific_returns.parquet",
    )


def _moment_cache_paths(folder: Path, model: str) -> tuple[Path, Path, Path]:
    return (
        folder / f"{model}_moment_meta.json",
        folder / f"{model}_factor_covariance.parquet",
        folder / f"{model}_specific_variance.parquet",
    )


def _covariance_columns(factor_names: list[str]) -> list[str]:
    return [f"cov::{row}::{col}" for row in factor_names for col in factor_names]


def _covariance_frame(rows: list[tuple], factor_names: list[str]) -> pd.DataFrame:
    columns = _covariance_columns(factor_names)
    records = []
    for asof, covariance in rows:
        values = np.asarray(covariance, dtype=float).reshape(-1)
        record = {"date": pd.Timestamp(asof).strftime("%Y-%m-%d")}
        record.update({name: float(value) for name, value in zip(columns, values)})
        records.append(record)
    return pd.DataFrame.from_records(records, columns=["date", *columns])


def _load_moment_cache(
    folder: Path,
    model: str,
    fingerprint: str,
    factor_names: list[str],
    codes,
    readonly: bool,
) -> Optional[RiskMomentCache]:
    meta_path, covariance_path, specific_path = _moment_cache_paths(folder, model)
    if not (meta_path.exists() and covariance_path.exists() and specific_path.exists()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != MOMENT_CACHE_VERSION or meta.get("fingerprint") != fingerprint:
        if readonly:
            raise RuntimeError(
                f"协方差缓存与当前数据不一致，当前流程只读取缓存，不重新计算: {folder}"
            )
        return None
    if list(meta.get("factor_names", [])) != list(factor_names):
        if readonly:
            raise RuntimeError(f"协方差缓存的因子名单与当前风险模型不一致: {folder}")
        return None

    covariance_table = pd.read_parquet(covariance_path)
    specific_variance = pd.read_parquet(specific_path)
    if "date" in specific_variance.columns:
        specific_variance = specific_variance.set_index("date")
    specific_variance.index = pd.DatetimeIndex(pd.to_datetime(specific_variance.index)).normalize()
    specific_variance.columns = specific_variance.columns.astype(str)
    specific_variance = specific_variance.reindex(columns=pd.Index(codes).astype(str))

    columns = _covariance_columns(factor_names)
    missing = [name for name in columns if name not in covariance_table.columns]
    if missing:
        if readonly:
            raise RuntimeError(f"协方差缓存缺少因子列: {missing[0]}")
        return None
    covariance = {}
    n_factors = len(factor_names)
    values = covariance_table.loc[:, columns].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(pd.to_datetime(covariance_table["date"])).normalize()
    for asof, row in zip(dates, values):
        covariance[pd.Timestamp(asof)] = row.reshape(n_factors, n_factors)
    return RiskMomentCache(
        model=model,
        fingerprint=fingerprint,
        factor_names=list(factor_names),
        codes=pd.Index(codes).astype(str),
        covariance=covariance,
        specific_variance=specific_variance,
    )


def _save_moment_cache(folder: Path, cache: RiskMomentCache, start, end, skipped: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    meta_path, covariance_path, specific_path = _moment_cache_paths(folder, cache.model)
    rows = [(asof, cache.covariance[asof]) for asof in sorted(cache.covariance)]
    _covariance_frame(rows, cache.factor_names).to_parquet(covariance_path, index=False)
    specific_out = cache.specific_variance.copy()
    specific_out.insert(0, "date", pd.to_datetime(specific_out.index).strftime("%Y-%m-%d"))
    specific_out.to_parquet(specific_path, index=False)
    dates = pd.DatetimeIndex(sorted(cache.covariance))
    meta_path.write_text(
        json.dumps(
            {
                "version": MOMENT_CACHE_VERSION,
                "model": cache.model,
                "fingerprint": cache.fingerprint,
                "start": str(pd.Timestamp(start).date()),
                "end": str(pd.Timestamp(end).date()),
                "first_valid": None if len(dates) == 0 else str(dates[0].date()),
                "last_valid": None if len(dates) == 0 else str(dates[-1].date()),
                "n_dates": int(len(dates)),
                "n_codes": int(cache.specific_variance.shape[1]),
                "factor_names": list(cache.factor_names),
                "skipped_dates": skipped,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def prepare_moment_cache(
    data: MarketData,
    config: PipelineConfig,
    factor_names: list[str],
    model: str = "cne5",
) -> Optional[RiskMomentCache]:
    folder = _cache_dir(data, config)
    if folder is None:
        return None
    cache = prepare_daily_risk_returns(data, config, model=model)
    if cache is None:
        return None
    key = (cache.fingerprint, model, tuple(factor_names), tuple(pd.Index(data.codes).astype(str)))
    cached = _MOMENT_CACHE.get(key)
    if cached is not None:
        return cached
    loaded = _load_moment_cache(
        folder,
        model,
        cache.fingerprint,
        factor_names,
        data.codes,
        readonly=bool(config.risk_cache_readonly),
    )
    if loaded is not None:
        _MOMENT_CACHE[key] = loaded
        print(f"已读取{model}调仓日因子协方差和特异方差缓存", flush=True)
    return loaded


def _moment_on(cache: Optional[RiskMomentCache], asof, codes) -> Optional[tuple[np.ndarray, np.ndarray]]:
    if cache is None:
        return None
    asof = pd.Timestamp(asof).normalize()
    covariance = cache.covariance.get(asof)
    if covariance is None or asof not in cache.specific_variance.index:
        return None
    specific = cache.specific_variance.loc[asof].reindex(pd.Index(codes).astype(str)).to_numpy(dtype=float)
    return np.asarray(covariance, dtype=float), specific


def _load_disk_cache(folder: Path, model: str, fingerprint: str, calendar, codes) -> Optional[DailyRiskReturns]:
    meta_path, factor_path, specific_path = _cache_paths(folder, model)
    if not (meta_path.exists() and factor_path.exists() and specific_path.exists()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("fingerprint") != fingerprint or meta.get("version") != CACHE_VERSION:
        return None
    factor_returns = pd.read_parquet(factor_path)
    specific_returns = pd.read_parquet(specific_path)
    if "date" in factor_returns.columns:
        factor_returns = factor_returns.set_index("date")
    if "date" in specific_returns.columns:
        specific_returns = specific_returns.set_index("date")
    factor_returns.index = pd.DatetimeIndex(pd.to_datetime(factor_returns.index)).normalize()
    specific_returns.index = pd.DatetimeIndex(pd.to_datetime(specific_returns.index)).normalize()
    specific_returns.columns = specific_returns.columns.astype(str)
    factor_returns = factor_returns.reindex(calendar)
    specific_returns = specific_returns.reindex(index=calendar, columns=codes)
    return DailyRiskReturns(model, fingerprint, factor_returns, specific_returns)


def _save_disk_cache(folder: Path, cache: DailyRiskReturns) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    meta_path, factor_path, specific_path = _cache_paths(folder, cache.model)
    factor_out = cache.factor_returns.copy()
    factor_out.insert(0, "date", pd.to_datetime(factor_out.index).strftime("%Y-%m-%d"))
    specific_out = cache.specific_returns.copy()
    specific_out.insert(0, "date", pd.to_datetime(specific_out.index).strftime("%Y-%m-%d"))
    factor_out.to_parquet(factor_path, index=False)
    specific_out.to_parquet(specific_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "version": CACHE_VERSION,
                "model": cache.model,
                "fingerprint": cache.fingerprint,
                "n_dates": int(len(cache.factor_returns)),
                "n_codes": int(cache.specific_returns.shape[1]),
                "factor_names": list(cache.factor_returns.columns),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _style_names_for_model(model: str, styles) -> list[str]:
    if model == "cne5" and styles is not None and styles.used_styles:
        return list(styles.used_styles)
    return ["size"]


def _raw_styles_on(data: MarketData, date, codes: pd.Index, model: str, styles) -> np.ndarray:
    cap = pd.to_numeric(data.market_cap.loc[date].reindex(codes), errors="coerce")
    if model == "cne5" and styles is not None and styles.used_styles:
        return styles.asof_matrix(date, codes)
    return _size_exposure(cap).reshape(-1, 1)


def _exposure_block_on(
    data: MarketData,
    date,
    codes: pd.Index,
    model: str,
    styles,
    industry_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    industry = industry_on(data.industry, date).reindex(codes)
    cap = pd.to_numeric(data.market_cap.loc[date].reindex(codes), errors="coerce").to_numpy(dtype=float)
    industry_reg, _ = _industry_matrix(industry, codes, names=industry_names, missing_as_nan=True)
    raw_styles = _raw_styles_on(data, date, codes, model, styles)
    if model == "cne5" and styles is not None and styles.used_styles:
        # 与 estimate_use4_volatility 相同：回归直接使用构造阶段的风格暴露和补全标记。
        style_mat = np.asarray(raw_styles, dtype=float)
        if style_mat.ndim == 1:
            style_mat = style_mat.reshape(-1, 1)
        imputed = styles.imputed_on(date, codes)
    else:
        style_mat, imputed = _impute_styles(raw_styles, industry_reg, cap)
    industry_reg, style_mat = _invalidate_incomplete_exposure(industry_reg, style_mat)
    return industry_reg, style_mat, imputed, cap, industry


def _simple_exposure_on(data: MarketData, date, codes: pd.Index) -> tuple[np.ndarray, list[str], pd.Series]:
    industry_names = _sample_industry_names(data)
    industry_reg, style_mat, _, _, industry = _exposure_block_on(
        data, date, codes, "simple", None, industry_names
    )
    industry_out, _ = _industry_matrix(industry, codes, names=industry_names, missing_as_nan=False)
    exposure = np.column_stack([np.ones(len(codes)), industry_out, style_mat])
    return exposure, _factor_names(industry_names, ["size"]), industry


def _cne5_exposure_on(data: MarketData, date, codes: pd.Index, styles) -> tuple[np.ndarray, list[str], pd.Series]:
    industry_names = _sample_industry_names(data)
    style_names = _style_names_for_model("cne5", styles)
    industry_reg, style_mat, _, _, industry = _exposure_block_on(
        data, date, codes, "cne5", styles, industry_names
    )
    industry_out, _ = _industry_matrix(industry, codes, names=industry_names, missing_as_nan=False)
    exposure = np.column_stack([np.ones(len(codes)), industry_out, style_mat])
    return exposure, _factor_names(industry_names, style_names), industry


def _regress_constrained_day(
    asset_return: np.ndarray,
    cap: np.ndarray,
    industry: np.ndarray,
    styles: np.ndarray,
    exclude: np.ndarray,
    leave_regression: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vol = volatility_mod()
    universe = np.ones(asset_return.shape[0], dtype=bool)
    factor_return, specific, _ = vol._regression_day(
        asset_return,
        cap,
        industry,
        styles,
        universe,
        exclude,
        leave_regression,
    )
    if np.isfinite(factor_return).any():
        in_regression = (
            np.all(np.isfinite(np.column_stack([industry, styles])), axis=1)
            & np.isfinite(asset_return)
            & np.isfinite(cap)
            & (cap > 0)
            & ~exclude
            & ~leave_regression
        )
        empty = np.all(np.abs(industry[in_regression]) <= 1e-12, axis=0) if in_regression.any() else np.ones(industry.shape[1], dtype=bool)
        if empty.any():
            # 当天回归宇宙里没有的行业无法识别，因子收益记 0。对应暴露也是 0，不影响拟合。
            factor_return = factor_return.copy()
            factor_return[1 : 1 + industry.shape[1]][empty] = 0.0
    return factor_return, specific


def _fill_resume_specific(
    data: MarketData,
    model: str,
    styles,
    industry_names: list[str],
    halt_mask: np.ndarray,
    factor_returns: np.ndarray,
    specific_returns: np.ndarray,
) -> None:
    if not np.any(halt_mask):
        return
    vol = volatility_mod()
    resume, spell_start = vol._resume_spell_start(halt_mask)
    rf = _risk_free_series(data).to_numpy(dtype=float)
    price = data.returns.reindex(index=data.calendar, columns=data.codes).to_numpy(dtype=float)
    codes = data.codes
    for date in range(halt_mask.shape[0]):
        names = np.flatnonzero(resume[date])
        if names.size == 0:
            continue
        starts = spell_start[date, names]
        for start in np.unique(starts):
            group = names[starts == start]
            start = int(start)
            tau = date - start + 1
            factor_window = factor_returns[start : date + 1]
            if not np.all(np.isfinite(factor_window)):
                continue
            factor_sum = factor_window.sum(axis=0)
            price_return = vol._cumulative_simple(price[start : date + 1, group])
            if np.all(np.isfinite(rf[start : date + 1])):
                cumulative = price_return - vol._cumulative_simple(rf[start : date + 1])
            else:
                cumulative = price_return
            # 复牌特质收益：暴露冻结为停牌前一日，因子收益仍用停牌首日至复牌日的每日因子收益。
            exposure_date = start - 1 if start > 0 else start
            industry, style_mat, _, _, _ = _exposure_block_on(
                data,
                data.calendar[exposure_date],
                codes,
                model,
                styles,
                industry_names,
            )
            design = np.column_stack([np.ones(group.size), industry[group], style_mat[group]])
            usable = np.all(np.isfinite(design), axis=1) & np.isfinite(cumulative)
            if not np.any(usable):
                continue
            residual = cumulative[usable] - design[usable] @ factor_sum
            specific_returns[date, group[usable]] = residual / np.sqrt(tau)


def _style_names(data: MarketData, config: PipelineConfig, model: str) -> list[str]:
    if model != "cne5":
        return []
    from pipeline.cne5_styles import build_available_cne5_styles

    return list(build_available_cne5_styles(data, min_obs=config.min_obs).used_styles)


def _compute_daily_returns(data: MarketData, config: PipelineConfig, model: str, fingerprint: str) -> DailyRiskReturns:
    codes = data.codes
    calendar = data.calendar
    styles = None
    if model == "cne5":
        from pipeline.cne5_styles import build_available_cne5_styles

        styles = build_available_cne5_styles(data, min_obs=config.min_obs)
    folder = _cache_dir(data, config)
    if config.risk_cache_readonly and folder is None:
        raise RuntimeError("当前流程只读取风险缓存，但没有指定缓存目录")
    if folder is not None:
        loaded = _load_disk_cache(folder, model, fingerprint, calendar, codes)
        if loaded is not None:
            print(f"已读取{model}日度因子收益和特质收益缓存", flush=True)
            return loaded
        if config.risk_cache_readonly:
            meta_path, factor_path, specific_path = _cache_paths(folder, model)
            missing = [str(path) for path in (meta_path, factor_path, specific_path) if not path.exists()]
            if missing:
                raise RuntimeError("风险缓存不完整，当前流程只读取缓存: " + "、".join(missing))
            raise RuntimeError(
                f"风险缓存指纹与当前数据不一致，当前流程只读取缓存，不重新计算: {folder}"
            )

    print(f"开始计算{model}日度因子收益和特质收益，共 {len(calendar)} 个交易日", flush=True)
    industry_names = _sample_industry_names(data)
    style_names = _style_names_for_model(model, styles)
    factor_names = _factor_names(industry_names, style_names)
    excess = excess_return_panel(data).to_numpy(dtype=float)
    halt_mask = _flag_mask(data.suspended, calendar, codes)
    st_mask = _flag_mask(data.is_st, calendar, codes)
    factor_values = np.full((len(calendar), len(factor_names)), np.nan)
    specific_values = np.full((len(calendar), len(codes)), np.nan)
    for i, dt in enumerate(calendar):
        # 第 0 日没有前一日收盘暴露，这一天不做因子收益回归。
        if i == 0:
            continue
        # 第 t 日超额收益对第 t-1 日收盘暴露回归。行业、风格和市值都取前一交易日。
        lag_dt = calendar[i - 1]
        industry, style_mat, imputed, cap, _ = _exposure_block_on(
            data, lag_dt, codes, model, styles, industry_names
        )
        resume_today = halt_mask[i - 1] & ~halt_mask[i]
        exclude = halt_mask[i] | resume_today
        leave_regression = st_mask[i] | imputed
        beta, resid = _regress_constrained_day(
            excess[i],
            cap,
            industry,
            style_mat,
            exclude,
            leave_regression,
        )
        factor_values[i] = beta
        specific_values[i] = resid
        if (i + 1) % 250 == 0 or i + 1 == len(calendar):
            print(f"{model}日度回归进度 {i + 1}/{len(calendar)}", flush=True)

    _fill_resume_specific(
        data,
        model,
        styles,
        industry_names,
        halt_mask,
        factor_values,
        specific_values,
    )
    factor_returns = pd.DataFrame(factor_values, index=calendar, columns=factor_names)
    specific_returns = pd.DataFrame(specific_values, index=calendar, columns=codes).astype("float32")
    cache = DailyRiskReturns(model, fingerprint, factor_returns, specific_returns)
    if folder is not None:
        if config.risk_cache_readonly:
            raise RuntimeError(f"当前流程只读取风险缓存，不写入 {folder}")
        _save_disk_cache(folder, cache)
        print(f"已保存{model}日度因子收益和特质收益到 {folder}", flush=True)
    return cache


_FINGERPRINT_MEMO: dict[tuple, str] = {}


def prepare_daily_risk_returns(
    data: MarketData,
    config: PipelineConfig,
    model: Optional[str] = None,
) -> Optional[DailyRiskReturns]:
    if model is None:
        if config.risk_model == "provided":
            return None
        model = "cne5" if config.risk_model == "cne5" else "simple"
    styles = None
    style_names = _style_names(data, config, model)
    if model == "cne5":
        from pipeline.cne5_styles import build_available_cne5_styles

        styles = build_available_cne5_styles(data, min_obs=config.min_obs)
        style_names = list(styles.used_styles)
    memo_key = (id(data), model, int(config.min_obs), tuple(style_names))
    fingerprint = _FINGERPRINT_MEMO.get(memo_key)
    if fingerprint is None:
        fingerprint = _fingerprint(data, model, style_names, styles=styles, min_obs=config.min_obs)
        _FINGERPRINT_MEMO[memo_key] = fingerprint
    key = (fingerprint, model)
    cached = _DAILY_CACHE.get(key)
    if cached is not None:
        return cached
    cache = _compute_daily_returns(data, config, model, fingerprint)
    _DAILY_CACHE[key] = cache
    return cache


def _asof_history(data: MarketData, asof):
    calendar = data.calendar
    asof = pd.Timestamp(asof).normalize()
    loc = int(calendar.searchsorted(asof, side="right")) - 1
    if loc < 1:
        raise ValueError(f"{asof.date()} 之前的历史太短，无法估计风险")
    return asof, calendar[: loc + 1]


def _use4_risk_from_cache(
    cache: DailyRiskReturns,
    data: MarketData,
    hist_dates,
    factor_names: list[str],
    asof,
    industry: np.ndarray,
    styles: np.ndarray,
    cap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vol = volatility_mod()
    factor = cache.factor_returns.reindex(index=hist_dates, columns=factor_names).to_numpy(dtype=float)
    specific = cache.specific_returns.reindex(index=hist_dates, columns=data.codes).to_numpy(dtype=float)
    gc.collect()
    params = vol._validate_parameters()
    notes: list[str] = []
    # 与 use4_volatility.estimate_use4_volatility 相同：只补同一天里缺失的部分因子。
    # 整行缺失的日期保持缺失，后面的协方差估计会跳过这些日期。
    partial_missing = np.isfinite(factor).any(axis=1) & ~np.isfinite(factor).all(axis=1)
    if partial_missing.any():
        factor = vol._em_impute_factor_returns(factor, params["factor"]["corr_halflife"])
        notes.append(f"有 {int(partial_missing.sum())} 天的因子收益只缺失一部分，已用 EM 算法填补。")
    valid_days = np.all(np.isfinite(factor), axis=1)
    if int(valid_days.sum()) < int(vol.MIN_HISTORY_DAYS):
        raise ValueError(
            f"{pd.Timestamp(asof).date()} 有效因子收益只有 {int(valid_days.sum())} 天，"
            f"少于 USE4 所需的 {int(vol.MIN_HISTORY_DAYS)} 天"
        )
    base_covariance, effective_n = vol._factor_covariance_base(factor, params["factor"], notes)
    eigen_covariance, _eigen_bias = vol._eigenfactor_adjust(base_covariance, effective_n, notes)
    factor_multiplier = vol._factor_volatility_multiplier(factor, params["factor"], notes)
    covariance = (factor_multiplier ** 2) * eigen_covariance
    covariance = 0.5 * (covariance + covariance.T)

    stats = vol._specific_time_series(specific, params["specific"])
    gamma = vol._specific_gamma(stats)
    time_series_vol = stats["volatility"].copy()
    time_series_vol[(stats["n_obs"] < 1) | (stats["variance"] <= 0)] = np.nan
    universe = np.ones(len(data.codes), dtype=bool)
    last_industry = np.where(np.isfinite(industry), industry, 0.0)
    last_styles = np.array(styles, dtype=float, copy=True)
    if last_styles.ndim == 1:
        last_styles = last_styles.reshape(-1, 1)
    structural, _scale = vol._structural_volatility(
        time_series_vol,
        gamma,
        last_industry,
        last_styles,
        cap,
        universe,
        notes,
    )
    blended = vol._blend(time_series_vol, structural, gamma)
    shrunk, _intensity = vol._bayesian_shrink(blended, cap, params["specific"]["shrinkage_q"])
    missing_specific = ~np.isfinite(shrunk) | (shrunk <= 0)
    if missing_specific.all():
        raise ValueError(f"{pd.Timestamp(asof).date()} 所有股票的特异波动都无法估计")
    if missing_specific.any():
        shrunk[missing_specific] = np.nanmedian(shrunk[~missing_specific])
    cap_panel = np.asarray(
        data.market_cap.reindex(index=hist_dates, columns=data.codes).to_numpy(),
        dtype=float,
    )
    specific_multiplier = vol._specific_volatility_multiplier(
        specific,
        cap_panel,
        None,
        universe,
        params["specific"],
        notes,
    )
    specific_variance = (specific_multiplier * shrunk) ** 2
    return covariance, specific_variance


def estimate_simple_risk(data: MarketData, asof, config: PipelineConfig) -> dict:
    asof, hist_dates = _asof_history(data, asof)
    codes = data.codes
    cache = prepare_daily_risk_returns(data, config, model="simple")
    exposure, factor_names, industry = _simple_exposure_on(data, asof, codes)
    ind_mat, ind_names = _industry_matrix(industry, codes, names=_sample_industry_names(data))
    cap = pd.to_numeric(data.market_cap.loc[asof].reindex(codes), errors="coerce").to_numpy(dtype=float)
    cov, spec = _use4_risk_from_cache(
        cache, data, hist_dates, factor_names, asof, ind_mat, exposure[:, -1:], cap
    )
    return {
        "factor_exposure": exposure,
        "factor_covariance": cov,
        "specific_variance": spec,
        "industry_exposure": ind_mat,
        "industry_names": ind_names,
        "factor_names": factor_names,
        "codes": codes,
        "asof": asof,
    }


def estimate_cne5_risk(data: MarketData, asof, config: PipelineConfig) -> dict:
    from pipeline.cne5_styles import build_available_cne5_styles

    asof, hist_dates = _asof_history(data, asof)
    codes = data.codes
    styles = build_available_cne5_styles(data, min_obs=config.min_obs)
    cache = prepare_daily_risk_returns(data, config, model="cne5")
    exposure, factor_names, industry = _cne5_exposure_on(data, asof, codes, styles)
    ind_mat, ind_names = _industry_matrix(industry, codes, names=_sample_industry_names(data))
    cap = pd.to_numeric(data.market_cap.loc[asof].reindex(codes), errors="coerce").to_numpy(dtype=float)
    n_style = len(styles.used_styles)
    style_mat = exposure[:, -n_style:] if n_style else np.zeros((len(codes), 0))
    asof_trade = pd.Timestamp(hist_dates[-1]).normalize()
    cached_moment = _moment_on(prepare_moment_cache(data, config, factor_names, model="cne5"), asof_trade, codes)
    if cached_moment is None:
        cov, spec = _use4_risk_from_cache(
            cache, data, hist_dates, factor_names, asof, ind_mat, style_mat, cap
        )
    else:
        cov, spec = cached_moment
    return {
        "factor_exposure": exposure,
        "factor_covariance": cov,
        "specific_variance": spec,
        "industry_exposure": ind_mat,
        "industry_names": ind_names,
        "factor_names": factor_names,
        "style_names": list(styles.used_styles),
        "skipped_styles": list(styles.skipped_styles),
        "codes": codes,
        "asof": asof,
    }


def build_cne5_moment_cache(
    data: MarketData,
    config: PipelineConfig,
    start="2010-01-01",
    end="2026-12-31",
    checkpoint_every: int = 100,
) -> RiskMomentCache:
    """按交易日估计 CNE5 因子协方差和特异方差，并写入风险缓存目录。

    请求区间内，有效因子收益不足 USE4 最短历史的日期会跳过。
    特异方差依赖当日行业、风格和市值，所以按日保存，不按调仓间隔抽样。
    """
    from pipeline.cne5_styles import build_available_cne5_styles

    folder = _cache_dir(data, config)
    if folder is None:
        raise RuntimeError("没有指定风险缓存目录，无法保存协方差和特异方差")
    if config.risk_cache_readonly:
        raise RuntimeError("当前配置只读取风险缓存，不能写入协方差和特异方差")

    styles = build_available_cne5_styles(data, min_obs=config.min_obs)
    daily = prepare_daily_risk_returns(data, config, model="cne5")
    if daily is None:
        raise RuntimeError("没有日度因子收益，无法估计协方差")
    codes = data.codes
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    dates = data.calendar[(data.calendar >= start) & (data.calendar <= end)]
    if len(dates) == 0:
        raise RuntimeError("请求区间内没有交易日")

    covariance = {}
    specific_rows = []
    specific_index = []
    skipped = []
    factor_names = None
    print(
        f"开始估计 CNE5 协方差和特异方差，{dates[0].date()} 至 {dates[-1].date()}，共 {len(dates)} 个交易日",
        flush=True,
    )
    for i, asof in enumerate(dates):
        try:
            asof_trade, hist_dates = _asof_history(data, asof)
            exposure, names, industry = _cne5_exposure_on(data, asof_trade, codes, styles)
            if factor_names is None:
                factor_names = list(names)
            elif list(names) != factor_names:
                raise RuntimeError(f"{asof_trade.date()} 的因子名单与前面日期不一致")
            ind_mat, _ = _industry_matrix(industry, codes, names=_sample_industry_names(data))
            cap = pd.to_numeric(data.market_cap.loc[asof_trade].reindex(codes), errors="coerce").to_numpy(dtype=float)
            n_style = len(styles.used_styles)
            style_mat = exposure[:, -n_style:] if n_style else np.zeros((len(codes), 0))
            cov, spec = _use4_risk_from_cache(
                daily, data, hist_dates, factor_names, asof_trade, ind_mat, style_mat, cap
            )
        except ValueError as exc:
            message = str(exc)
            if "有效因子收益只有" in message or "历史太短" in message:
                skipped.append(str(pd.Timestamp(asof).date()))
                continue
            raise
        covariance[pd.Timestamp(asof).normalize()] = np.asarray(cov, dtype=float)
        specific_rows.append(np.asarray(spec, dtype=float))
        specific_index.append(pd.Timestamp(asof).normalize())
        done = len(covariance)
        if done % checkpoint_every == 0 or i + 1 == len(dates):
            print(
                f"协方差进度 {i + 1}/{len(dates)}，已保存候选 {done} 天，当前 {pd.Timestamp(asof).date()}",
                flush=True,
            )
            partial = RiskMomentCache(
                model="cne5",
                fingerprint=daily.fingerprint,
                factor_names=factor_names,
                codes=pd.Index(codes).astype(str),
                covariance=covariance,
                specific_variance=pd.DataFrame(specific_rows, index=pd.DatetimeIndex(specific_index), columns=pd.Index(codes).astype(str)),
            )
            _save_moment_cache(folder, partial, dates[0], dates[-1], skipped)

    if not covariance or factor_names is None:
        raise RuntimeError("请求区间内没有算出任何协方差")
    cache = RiskMomentCache(
        model="cne5",
        fingerprint=daily.fingerprint,
        factor_names=factor_names,
        codes=pd.Index(codes).astype(str),
        covariance=covariance,
        specific_variance=pd.DataFrame(
            specific_rows,
            index=pd.DatetimeIndex(specific_index),
            columns=pd.Index(codes).astype(str),
        ),
    )
    _save_moment_cache(folder, cache, dates[0], dates[-1], skipped)
    _MOMENT_CACHE.clear()
    print(
        f"已保存 CNE5 协方差和特异方差到 {folder}，"
        f"{cache.specific_variance.index[0].date()} 至 {cache.specific_variance.index[-1].date()}，"
        f"共 {len(cache.covariance)} 天，跳过 {len(skipped)} 天",
        flush=True,
    )
    return cache


def estimate_risk(data: MarketData, asof, config: PipelineConfig) -> dict:
    if config.risk_model == "provided":
        if not data.provided_risk:
            raise ValueError("risk_model=provided 时必须提供 provided_risk")
        return data.provided_risk
    if config.risk_model == "cne5":
        return estimate_cne5_risk(data, asof, config)
    return estimate_simple_risk(data, asof, config)
