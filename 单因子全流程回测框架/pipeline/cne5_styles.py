# -*- coding: utf-8 -*-
"""按组合优化同一套 CNE5 规则构造风格暴露。

描述子窗口、停牌剔除、上市天数、去极值和市值加权标准化都调用
`组合优化/cne5_descriptors.py`。当前数据缺哪一项描述子，就跳过对应风格，
其余风格仍按同一套规则计算。
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from pipeline.align import industry_on
from pipeline.imports import cne5_mod
from pipeline.schema import MarketData

STYLE_ORDER = (
    "beta",
    "momentum",
    "size",
    "earnings_yield",
    "residual_volatility",
    "growth",
    "book_to_price",
    "leverage",
    "liquidity",
    "non_linear_size",
)
STYLE_VERSION = "cne5_optimizer_v1"

_STYLE_CACHE: dict[tuple, "CNE5StyleResult"] = {}

_STYLE_DESCRIPTORS = {
    "beta": (("beta",), (1.00,)),
    "momentum": (("rstr",), (1.00,)),
    "size": (("lncap",), (1.00,)),
    "earnings_yield": (("epibs", "etop", "cetop"), (0.68, 0.11, 0.21)),
    "residual_volatility": (("dastd", "cmra", "hsigma"), (0.74, 0.16, 0.10)),
    "growth": (("sgro", "egro", "egibs", "egibs_s"), (0.47, 0.24, 0.18, 0.11)),
    "book_to_price": (("btop",), (1.00,)),
    "leverage": (("mlev", "dtoa", "blev"), (0.38, 0.35, 0.27)),
    "liquidity": (("stom", "stoq", "stoa"), (0.35, 0.35, 0.30)),
}


@dataclass
class CNE5StyleResult:
    panels: Dict[str, pd.DataFrame]
    used_styles: list[str]
    skipped_styles: list[str]
    notes: list[str] = field(default_factory=list)
    imputed: Optional[pd.DataFrame] = None

    def asof_matrix(self, date, codes: pd.Index) -> np.ndarray:
        cols = []
        for name in self.used_styles:
            panel = self.panels[name]
            if date in panel.index:
                row = pd.to_numeric(panel.loc[date].reindex(codes), errors="coerce")
            else:
                row = pd.Series(np.nan, index=codes)
            cols.append(row.to_numpy(dtype=float))
        if not cols:
            return np.zeros((len(codes), 0), dtype=float)
        return np.column_stack(cols)

    def imputed_on(self, date, codes: pd.Index) -> np.ndarray:
        if self.imputed is None:
            return np.zeros(len(codes), dtype=bool)
        if date in self.imputed.index:
            row = self.imputed.loc[date].reindex(codes)
        else:
            row = pd.Series(False, index=codes)
        return row.fillna(False).to_numpy(dtype=bool)


def _panel(frame: Optional[pd.DataFrame], calendar, codes) -> Optional[pd.DataFrame]:
    if frame is None:
        return None
    out = frame
    if not isinstance(out.index, pd.DatetimeIndex) or not out.index.equals(calendar) or list(out.columns.astype(str)) != list(codes.astype(str)):
        out = frame.copy()
        out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).normalize()
        out.columns = out.columns.astype(str)
        out = out.reindex(index=calendar, columns=codes)
    if all(np.issubdtype(dtype, np.number) for dtype in out.dtypes):
        return out
    return out.apply(pd.to_numeric, errors="coerce")


def _descriptor(data: MarketData, *names: str) -> Optional[pd.DataFrame]:
    store = data.fundamental_descriptors or {}
    for name in names:
        if name in store and store[name] is not None:
            return _panel(store[name], data.calendar, data.codes)
    return None


def _coverage_ok(panel: pd.DataFrame, min_obs: int) -> bool:
    if panel is None or panel.empty:
        return False
    values = panel.to_numpy(copy=False)
    counts = np.isfinite(values).sum(axis=1)
    return bool((counts >= min_obs).any())


def _industry_names(data: MarketData) -> list[str]:
    names = set()
    industry = data.industry
    columns = [industry] if isinstance(industry, pd.Series) else [industry[col] for col in industry.columns]
    for series in columns:
        for value in series.dropna().unique():
            text = str(value)
            if text not in {"", "nan", "None", "<NA>"}:
                names.add(text)
    return sorted(names)


def _industry_matrix_on(data: MarketData, date, codes: pd.Index, names: list[str]) -> np.ndarray:
    industry = industry_on(data.industry, date).reindex(codes)
    mat = np.full((len(codes), len(names)), np.nan, dtype=float)
    name_to_i = {name: i for i, name in enumerate(names)}
    for j, code in enumerate(codes):
        name = industry.get(code)
        if pd.isna(name) or str(name) not in name_to_i:
            continue
        mat[j, :] = 0.0
        mat[j, name_to_i[str(name)]] = 1.0
    return mat


def _flag_mask(panel, calendar, codes) -> np.ndarray:
    if panel is None:
        return np.zeros((len(calendar), len(codes)), dtype=bool)
    frame = panel.reindex(index=calendar, columns=codes)
    values = frame.to_numpy()
    if values.dtype == bool:
        return values
    numeric = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return np.isfinite(numeric) & (numeric > 0)


def _result_from_saved(saved: dict, min_obs: int) -> Optional[CNE5StyleResult]:
    panels = {}
    for name in STYLE_ORDER:
        panel = saved.get(name)
        if panel is None:
            continue
        if _coverage_ok(panel, min_obs):
            panels[name] = panel
    if not panels:
        return None
    used = [name for name in STYLE_ORDER if name in panels]
    skipped = [name for name in STYLE_ORDER if name not in panels]
    imputed = saved.get("imputed")
    return CNE5StyleResult(
        panels=panels,
        used_styles=used,
        skipped_styles=skipped,
        notes=["使用已保存的 CNE5 风格暴露"],
        imputed=imputed,
    )


def _cmra_panel(cne5, log_excess: np.ndarray, listed: np.ndarray) -> np.ndarray:
    """按日计算 CMRA，避免一次生成 (T, 12, N) 的月度立方体。"""
    n_dates, n_names = log_excess.shape
    out = np.full((n_dates, n_names), np.nan)
    n_months = int(cne5.CMRA_MONTHS)
    month_days = int(cne5.CMRA_MONTH_DAYS)
    length = n_months * month_days
    for date in range(n_dates):
        bounds = cne5._history_slice(date, length, cne5.DESCRIPTOR_LAG)
        if bounds is None:
            continue
        start, end = bounds
        block = log_excess[start:end].reshape(n_months, month_days, n_names)
        covered = cne5._month_covered(listed[date], date, start, n_months, month_days)
        observed = covered & np.isfinite(block).any(axis=1)
        month_sum = np.where(observed, np.nansum(block, axis=1), np.nan)
        out[date] = cne5._cumulative_range(month_sum[None, :, :])[0]
    return out


def _market_descriptors(data: MarketData, notes: list[str]) -> dict[str, np.ndarray]:
    cne5 = cne5_mod()
    calendar = data.calendar
    codes = data.codes
    returns = _panel(data.returns, calendar, codes).to_numpy(dtype=float)
    cap = _panel(data.market_cap, calendar, codes).to_numpy(dtype=float)
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
    n_dates, n_names = returns.shape
    if data.risk_free is None:
        risk_free = np.zeros(n_dates, dtype=float)
    else:
        risk_free = pd.to_numeric(pd.Series(data.risk_free).reindex(calendar), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    excess = cne5._simple_excess(returns, risk_free)
    log_excess = cne5._log_excess_return(returns, risk_free)
    del returns
    halt_mask = _flag_mask(data.suspended, calendar, codes)
    blocked = halt_mask | cne5._resume_day(halt_mask)
    del halt_mask
    if data.listing_days is None:
        listed = np.full((n_dates, n_names), np.nan)
        notes.append("缺少上市天数，CMRA 和流动性窗口无法按上市日判断是否回看满")
    else:
        listed = _panel(data.listing_days, calendar, codes).to_numpy(dtype=float)
    not_listed = ~np.isfinite(listed) | (listed < 1)
    excess[blocked | not_listed] = np.nan
    log_excess[blocked | not_listed] = np.nan
    del blocked
    universe = np.ones(n_names, dtype=bool)
    market = cne5._universe_excess_return(excess, cap, universe)
    beta, hsigma = cne5._rolling_beta_hsigma(excess, market)
    del market
    descriptors = {
        "beta": beta,
        "hsigma": hsigma,
        "dastd": cne5._rolling_ew_volatility(excess),
        "rstr": cne5._rolling_relative_strength(log_excess),
        "lncap": np.log(cap),
    }
    del excess
    gc.collect()
    if data.listing_days is not None:
        descriptors["cmra"] = _cmra_panel(cne5, log_excess, listed)
    else:
        descriptors["cmra"] = np.full((n_dates, n_names), np.nan)
    del log_excess
    gc.collect()

    volume = _panel(data.volume, calendar, codes)
    shares = _panel(data.shares_outstanding, calendar, codes)
    amount = _panel(data.turnover, calendar, codes)
    turnover = None
    if volume is not None and shares is not None:
        turnover = cne5._divide(volume.to_numpy(dtype=float), shares.to_numpy(dtype=float))
    elif amount is not None:
        turnover = cne5._divide(amount.to_numpy(dtype=float), cap)
        notes.append("缺少成交量或股本，流动性改用成交额/市值")
    del volume, shares, amount
    gc.collect()
    if turnover is not None and data.listing_days is not None:
        turnover[~(np.isfinite(turnover)) | not_listed] = np.nan
        descriptors["stom"], descriptors["stoq"], descriptors["stoa"] = cne5._rolling_liquidity(turnover, listed)
    else:
        nan_panel = np.full((n_dates, n_names), np.nan)
        descriptors["stom"] = nan_panel
        descriptors["stoq"] = nan_panel.copy()
        descriptors["stoa"] = nan_panel.copy()
        if turnover is None:
            notes.append("缺少成交和股本，跳过 liquidity")
    del turnover, listed, not_listed, cap
    gc.collect()
    return descriptors


def _fundamental_descriptors(data: MarketData) -> dict[str, Optional[pd.DataFrame]]:
    btop = _descriptor(data, "btop")
    if btop is None:
        pb = _descriptor(data, "pb", "pbMRQ")
        if pb is not None:
            btop = 1.0 / pb.where(pb > 0)
    etop = _descriptor(data, "etop")
    if etop is None:
        pe = _descriptor(data, "pe", "peTTM")
        if pe is not None:
            etop = 1.0 / pe.where(pe > 0)
    return {
        "btop": btop,
        "etop": etop,
        "cetop": _descriptor(data, "cetop"),
        "epibs": _descriptor(data, "epibs"),
        "sgro": _descriptor(data, "sgro"),
        "egro": _descriptor(data, "egro"),
        "egibs": _descriptor(data, "egibs"),
        "egibs_s": _descriptor(data, "egibs_s"),
        "mlev": _descriptor(data, "mlev"),
        "dtoa": _descriptor(data, "dtoa", "liabilityToAsset"),
        "blev": _descriptor(data, "blev"),
    }


def _style_score_on_day(raw_columns, weights, industry, cap, universe, cne5):
    standardized_columns = []
    kept_weights = []
    for column, weight in enumerate(weights):
        values = raw_columns[:, column]
        if not np.isfinite(values).any():
            continue
        try:
            cleaned = cne5._clean_descriptor(values, universe)
            standardized_columns.append(cne5._standardize(cleaned, cap, universe))
        except cne5._ExposureNotReady:
            continue
        kept_weights.append(float(weight))
    if not standardized_columns:
        return None, None
    combined = cne5._combine_descriptors(
        np.column_stack(standardized_columns),
        np.asarray(kept_weights, dtype=float),
    )
    was_missing = ~np.isfinite(combined)
    imputed = cne5._impute_style(combined, industry, cap, universe)
    try:
        score = cne5._standardize(imputed, cap, universe)
    except cne5._ExposureNotReady:
        return None, None
    return score, was_missing & np.isfinite(imputed)


_STYLE_KEY_CACHE: dict[tuple, tuple] = {}


def _style_cache_key(data: MarketData, min_obs: int) -> tuple:
    memo_key = (id(data), int(min_obs))
    cached = _STYLE_KEY_CACHE.get(memo_key)
    if cached is not None:
        return cached
    suspended_sum = -1 if data.suspended is None else int(np.asarray(data.suspended).sum())
    listing_sum = -1.0 if data.listing_days is None else float(np.nansum(data.listing_days.to_numpy(copy=False)))
    return_sum = float(np.nansum(data.returns.to_numpy(copy=False)))
    cap_sum = float(np.nansum(data.market_cap.to_numpy(copy=False)))
    saved = None if not data.cne5_styles else tuple(sorted(str(name) for name in data.cne5_styles))
    fields = None if not data.fundamental_descriptors else tuple(sorted(data.fundamental_descriptors))
    key = (
        id(data),
        int(min_obs),
        int(len(data.calendar)),
        int(len(data.codes)),
        str(pd.Timestamp(data.calendar[0]).date()),
        str(pd.Timestamp(data.calendar[-1]).date()),
        return_sum,
        cap_sum,
        suspended_sum,
        listing_sum,
        fields,
        saved,
    )
    _STYLE_KEY_CACHE[memo_key] = key
    return key


def build_available_cne5_styles(data: MarketData, min_obs: int = 8, use_cache: bool = True) -> CNE5StyleResult:
    cache_key = _style_cache_key(data, min_obs)
    if use_cache and cache_key in _STYLE_CACHE:
        return _STYLE_CACHE[cache_key]
    if data.cne5_styles:
        saved = _result_from_saved(data.cne5_styles, min_obs)
        if saved is not None:
            if use_cache:
                _STYLE_CACHE[cache_key] = saved
            return saved

    calendar = data.calendar
    codes = data.codes
    notes: list[str] = ["风格暴露按组合优化同一套 CNE5 规则构造"]
    print("开始按 CNE5 规则构造风格暴露", flush=True)
    market = _market_descriptors(data, notes)
    fundamentals = _fundamental_descriptors(data)
    raw_panels: dict[str, np.ndarray] = {}
    raw_panels.update(market)
    for name, panel in fundamentals.items():
        if panel is not None:
            raw_panels[name] = panel.to_numpy(dtype=float)
    del market, fundamentals
    data.volume = None
    data.shares_outstanding = None
    data.fundamental_descriptors = None
    gc.collect()

    available_styles = []
    for style, (desc_names, _weights) in _STYLE_DESCRIPTORS.items():
        present = [name for name in desc_names if name in raw_panels and np.isfinite(raw_panels[name]).any()]
        if not present:
            known = [name for name in desc_names if name in raw_panels]
            if known:
                notes.append(f"{style} 描述子窗口尚未覆盖，跳过 {style}")
            else:
                notes.append(f"缺少{style}描述子，跳过 {style}")
            continue
        missing = [name for name in desc_names if name not in present]
        if missing:
            notes.append(f"{style} 仅使用可获取描述子，缺少 " + "、".join(missing))
        available_styles.append(style)

    if "size" not in available_styles:
        notes.append("市值覆盖不足，跳过 size 和 non_linear_size")

    cne5 = cne5_mod()
    cap = np.asarray(data.market_cap.reindex(index=calendar, columns=codes), dtype=float)
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
    gc.collect()
    industry_names = _industry_names(data)
    n_dates, n_names = cap.shape
    style_values = {name: np.full((n_dates, n_names), np.nan, dtype=np.float32) for name in available_styles}
    if "size" in available_styles:
        style_values["non_linear_size"] = np.full((n_dates, n_names), np.nan, dtype=np.float32)
    imputed_values = np.zeros((n_dates, n_names), dtype=bool)
    universe = np.ones(n_names, dtype=bool)

    for date in range(n_dates):
        industry = _industry_matrix_on(data, calendar[date], codes, industry_names)
        day_cap = cap[date]
        day_universe = universe & np.isfinite(day_cap) & (day_cap > 0)
        day_scores = {}
        day_imputed = np.zeros(n_names, dtype=bool)
        for style in available_styles:
            desc_names, weights = _STYLE_DESCRIPTORS[style]
            columns = []
            kept_weights = []
            for desc_name, weight in zip(desc_names, weights):
                panel = raw_panels.get(desc_name)
                if panel is None:
                    continue
                columns.append(panel[date])
                kept_weights.append(weight)
            if not columns:
                continue
            score, imputed_flag = _style_score_on_day(
                np.column_stack(columns),
                kept_weights,
                industry,
                day_cap,
                day_universe,
                cne5,
            )
            if score is None:
                continue
            day_scores[style] = score
            day_imputed |= imputed_flag
        if "residual_volatility" in day_scores and "beta" in day_scores:
            try:
                ortho = cne5._regression_orthogonalize(
                    day_scores["residual_volatility"],
                    day_scores["beta"],
                    day_cap,
                    day_universe,
                )
                day_scores["residual_volatility"] = cne5._standardize(ortho, day_cap, day_universe)
            except cne5._ExposureNotReady:
                day_scores.pop("residual_volatility", None)
        if "size" in day_scores:
            try:
                nlsize = cne5._regression_orthogonalize(day_scores["size"] ** 3, day_scores["size"], day_cap, day_universe)
                nlsize = cne5._clean_descriptor(nlsize, day_universe)
                day_scores["non_linear_size"] = cne5._standardize(nlsize, day_cap, day_universe)
            except cne5._ExposureNotReady:
                pass
        for style, score in day_scores.items():
            style_values[style][date] = score.astype(np.float32)
        imputed_values[date] = day_imputed
        if (date + 1) % 250 == 0 or date + 1 == n_dates:
            print(f"CNE5 风格进度 {date + 1}/{n_dates}", flush=True)

    del raw_panels, cap
    gc.collect()
    panels: dict[str, pd.DataFrame] = {}
    for name in STYLE_ORDER:
        values = style_values.pop(name, None)
        if values is None:
            continue
        counts = np.isfinite(values).sum(axis=1)
        if bool((counts >= min_obs).any()):
            panels[name] = pd.DataFrame(values, index=calendar, columns=codes)
        else:
            notes.append(f"{name} 有效样本不足，跳过 {name}")
        del values
        gc.collect()

    used = [name for name in STYLE_ORDER if name in panels]
    skipped = [name for name in STYLE_ORDER if name not in panels]
    if not used:
        raise ValueError("当前数据无法构造任何 CNE5 风格因子")
    result = CNE5StyleResult(
        panels=panels,
        used_styles=used,
        skipped_styles=skipped,
        notes=notes,
        imputed=pd.DataFrame(imputed_values, index=calendar, columns=codes),
    )
    if use_cache:
        _STYLE_CACHE[cache_key] = result
    return result


def save_cne5_styles(result: CNE5StyleResult, out_dir) -> None:
    from pathlib import Path
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in list(result.panels):
        panel = result.panels[name]
        out = panel.copy()
        out.insert(0, "date", pd.to_datetime(out.index).strftime("%Y-%m-%d"))
        out.to_parquet(out_dir / f"{name}.parquet", index=False)
        del out
        gc.collect()
    if result.imputed is not None:
        out = result.imputed.astype("int8")
        out.insert(0, "date", pd.to_datetime(out.index).strftime("%Y-%m-%d"))
        out.to_parquet(out_dir / "imputed.parquet", index=False)
        del out
        gc.collect()
    meta = {
        "version": STYLE_VERSION,
        "used_styles": result.used_styles,
        "skipped_styles": result.skipped_styles,
        "notes": result.notes,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_incremental_factors(
    data: MarketData,
    existing_factor_names: Iterable[str] | None = None,
    baseline: str = "auto",
) -> tuple[dict[str, pd.DataFrame], str]:
    names = [str(x) for x in (existing_factor_names or [])]
    has_existing = bool(data.existing_factors)
    if baseline == "existing" or (baseline == "auto" and has_existing):
        chosen = names or list(data.existing_factors)
        missing = [name for name in chosen if name not in data.existing_factors]
        if missing:
            raise KeyError(f"缺少已有因子: {missing}")
        if not chosen:
            raise ValueError("增量检验指定使用已有因子，但当前没有已有因子")
        return {name: data.existing_factors[name] for name in chosen}, "existing"
    styles = build_available_cne5_styles(data)
    return dict(styles.panels), "cne5"
