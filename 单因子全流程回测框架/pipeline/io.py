# -*- coding: utf-8 -*-
"""把目录、字典或 DataFrame 装成统一的 MarketData。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import pandas as pd

from pipeline.align import normalize_code
from pipeline.imports import factor_test_mod
from pipeline.schema import MarketData

PathLike = Union[str, Path]

PANEL_FILES = {
    "close": ("close.csv", "prices.csv", "close.parquet"),
    "returns": ("returns.csv", "return.csv", "returns.parquet"),
    "alpha": ("alpha.csv", "factor.csv", "alpha.parquet"),
    "market_cap": ("market_cap.csv", "mktcap.csv", "market_cap.parquet"),
    "turnover": ("turnover.csv", "amount.csv", "turnover.parquet"),
    "volume": ("volume.csv", "volume.parquet"),
    "shares_outstanding": ("shares_outstanding.csv", "shares.csv", "shares_outstanding.parquet"),
    "volatility": ("volatility.csv", "volatility.parquet"),
    "limit_status": ("limit_status.csv", "limit_status.parquet"),
    "suspended": ("suspended.csv", "halted.csv", "suspended.parquet"),
    "preclose": ("preclose.csv", "preclose.parquet"),
    "vwap": ("vwap.csv", "vwap.parquet"),
    "limit_status_allday": ("limit_status_allday.csv", "limit_status_allday.parquet"),
    "benchmark_weight": ("benchmark_weight.csv", "benchmark_weight.parquet"),
    "listing_days": ("listing_days.csv", "listing_days.parquet"),
    "is_st": ("is_st.csv", "is_st.parquet"),
}

OPTIONAL_PANELS = {
    "turnover",
    "volume",
    "shares_outstanding",
    "volatility",
    "limit_status",
    "suspended",
    "preclose",
    "vwap",
    "limit_status_allday",
    "benchmark_weight",
    "listing_days",
    "is_st",
}


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.Series):
            return obj.to_frame()
        if isinstance(obj, pd.DataFrame):
            return obj
        raise TypeError(f"不支持的 pickle 对象: {path}")
    raise ValueError(f"不支持的文件格式: {path}")


def load_panel_frame(source: Any, value_name: str = "value") -> pd.DataFrame:
    """宽表、长表、文件路径都可以转成日期 x 股票面板。"""
    if isinstance(source, (str, Path)):
        ft = factor_test_mod()
        panel = ft.load_panel(source, value_name=value_name)
        return panel.astype("float32")
    if isinstance(source, pd.Series):
        source = source.to_frame()
    if not isinstance(source, pd.DataFrame):
        raise TypeError(f"无法把 {type(source)} 转成面板")

    frame = source.copy()
    cols_lower = {str(c).strip().lower(): c for c in frame.columns}
    date_col = next((cols_lower[k] for k in ("date", "trade_date", "datetime", "日期") if k in cols_lower), None)
    code_col = next((cols_lower[k] for k in ("code", "stock", "symbol", "股票代码", "代码") if k in cols_lower), None)
    if date_col and code_col:
        value_col = next(
            (
                cols_lower[k]
                for k in (value_name, "value", "alpha", "factor", "ret", "return", "close", "mktcap")
                if k in cols_lower and cols_lower[k] not in {date_col, code_col}
            ),
            None,
        )
        if value_col is None:
            remain = [c for c in frame.columns if c not in {date_col, code_col}]
            if len(remain) != 1:
                raise ValueError("长表无法识别数值列")
            value_col = remain[0]
        panel = frame.pivot(index=date_col, columns=code_col, values=value_col)
    else:
        if not isinstance(frame.index, pd.DatetimeIndex):
            first = frame.columns[0]
            parsed = pd.to_datetime(frame[first], errors="coerce")
            if parsed.notna().mean() >= 0.8:
                frame = frame.set_index(first)
        panel = frame
    panel.index = pd.DatetimeIndex(pd.to_datetime(panel.index)).normalize()
    panel = panel.sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]
    panel.columns = [normalize_code(c) for c in panel.columns]
    return panel.apply(pd.to_numeric, errors="coerce").astype("float32")


def load_industry(source: Any):
    if isinstance(source, (pd.Series, pd.DataFrame)):
        if isinstance(source, pd.Series):
            s = source.copy()
            s.index = [normalize_code(c) for c in s.index]
            return s
        frame = source.copy()
        cols_lower = {str(c).strip().lower(): c for c in frame.columns}
        if "code" in cols_lower and ("industry" in cols_lower or "行业" in cols_lower):
            code_col = cols_lower["code"]
            ind_col = cols_lower.get("industry", cols_lower.get("行业"))
            s = frame.drop_duplicates(code_col).set_index(code_col)[ind_col]
            s.index = [normalize_code(c) for c in s.index]
            return s.astype(str)
        return frame
    ft = factor_test_mod()
    return ft.load_industry(source)


def load_industry_weights(source: Any):
    if isinstance(source, (pd.Series, pd.DataFrame)):
        if isinstance(source, pd.Series):
            s = pd.to_numeric(source, errors="coerce")
            s.index = s.index.astype(str)
            return s
        frame = source.copy()
        cols_lower = {str(c).strip().lower(): c for c in frame.columns}
        if ("industry" in cols_lower or "行业" in cols_lower) and (
            "weight" in cols_lower or "权重" in cols_lower
        ):
            ind_col = cols_lower.get("industry", cols_lower.get("行业"))
            w_col = cols_lower.get("weight", cols_lower.get("权重"))
            if "date" not in cols_lower and "日期" not in cols_lower:
                s = frame.drop_duplicates(ind_col).set_index(ind_col)[w_col]
                s.index = s.index.astype(str)
                return pd.to_numeric(s, errors="coerce")
        return frame
    ft = factor_test_mod()
    return ft.load_industry_weights(source)


def _find_file(data_dir: Path, names: tuple[str, ...]) -> Optional[Path]:
    for name in names:
        path = data_dir / name
        if path.exists():
            return path
    return None


def load_calendar(data_dir: Path, fallback_index) -> pd.DatetimeIndex:
    path = _find_file(data_dir, ("calendar.csv", "trade_calendar.csv", "交易日历.csv"))
    if path is None:
        return pd.DatetimeIndex(pd.to_datetime(fallback_index)).normalize().unique().sort_values()
    raw = _read_table(path)
    series = raw.iloc[:, 0]
    dates = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce")).dropna().unique().sort_values()
    if len(dates) == 0:
        raise ValueError(f"{path} 没有有效交易日")
    return dates.normalize()


def load_cne5_styles(data_dir: Path) -> dict[str, pd.DataFrame] | None:
    folder = data_dir / "cne5"
    if not folder.is_dir():
        return None
    from pipeline.cne5_styles import STYLE_ORDER, STYLE_VERSION

    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != STYLE_VERSION:
        return None

    styles = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".csv", ".parquet"} and path.stem in STYLE_ORDER:
            styles[path.stem] = load_panel_frame(path, value_name=path.stem)
    imputed_path = folder / "imputed.parquet"
    if imputed_path.exists():
        styles["imputed"] = load_panel_frame(imputed_path, value_name="imputed")
    return styles or None


def load_fundamental_descriptors(data_dir: Path) -> dict[str, pd.DataFrame] | None:
    folder = data_dir / "fields"
    descriptors: dict[str, pd.DataFrame] = {}
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet", ".pkl"}:
                descriptors[path.stem] = load_panel_frame(path, value_name=path.stem)
    if "btop" not in descriptors and "pb" in descriptors:
        pb = descriptors["pb"].where(descriptors["pb"] > 0)
        descriptors["btop"] = 1.0 / pb
    if "etop" not in descriptors and "pe" in descriptors:
        pe = descriptors["pe"].where(descriptors["pe"] > 0)
        descriptors["etop"] = 1.0 / pe
    keep = {
        "btop",
        "etop",
        "cetop",
        "epibs",
        "sgro",
        "egro",
        "egibs",
        "egibs_s",
        "mlev",
        "dtoa",
        "blev",
        "liabilityToAsset",
        "pb",
        "pe",
    }
    descriptors = {key: value for key, value in descriptors.items() if key in keep}
    if "btop" in descriptors:
        descriptors.pop("pb", None)
    if "etop" in descriptors:
        descriptors.pop("pe", None)
    return descriptors or None


def load_existing_factors(data_dir: Path) -> dict[str, pd.DataFrame]:
    folder = data_dir / "existing_factors"
    factors: dict[str, pd.DataFrame] = {}
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet", ".pkl"}:
                factors[path.stem] = load_panel_frame(path, value_name=path.stem)
    combined = _find_file(data_dir, ("existing_factors.csv", "old_factors.csv"))
    if combined is not None:
        raw = _read_table(combined)
        cols_lower = {str(c).strip().lower(): c for c in raw.columns}
        date_col = next((cols_lower[k] for k in ("date", "日期") if k in cols_lower), None)
        code_col = next((cols_lower[k] for k in ("code", "股票代码", "代码") if k in cols_lower), None)
        if date_col is None or code_col is None:
            raise ValueError("existing_factors.csv 需要 date 和 code 列")
        for col in raw.columns:
            if col in {date_col, code_col}:
                continue
            factors[str(col)] = load_panel_frame(raw[[date_col, code_col, col]], value_name=str(col))
    return factors


def load_benchmark_returns(data_dir: PathLike) -> Optional[pd.Series]:
    """读取含分红的成分股基准收益。"""
    path = _find_file(Path(data_dir), ("benchmark_returns.csv", "benchmark_returns.parquet"))
    if path is None:
        return None
    raw = _read_table(path)
    cols = {str(c).strip().lower(): c for c in raw.columns}
    date_col = next((cols[k] for k in ("date", "trade_date", "datetime", "日期") if k in cols), raw.columns[0])
    ret_col = next((cols[k] for k in ("returns", "return", "ret") if k in cols), None)
    if ret_col is None:
        raise ValueError(f"{path} 需要 returns 列")
    index = pd.DatetimeIndex(pd.to_datetime(raw[date_col])).normalize()
    returns = pd.Series(pd.to_numeric(raw[ret_col], errors="coerce").to_numpy(), index=index, name="return")
    return returns[~returns.index.duplicated(keep="last")].sort_index()


def load_benchmark_index(data_dir: PathLike) -> tuple[Optional[pd.Series], Optional[pd.Series]]:
    """读取官方指数收盘价和收盘到收盘收益。"""
    path = _find_file(Path(data_dir), ("benchmark_index.csv", "benchmark_index.parquet"))
    if path is None:
        return None, None
    raw = _read_table(path)
    cols = {str(c).strip().lower(): c for c in raw.columns}
    date_col = next((cols[k] for k in ("date", "trade_date", "datetime", "日期") if k in cols), raw.columns[0])
    index = pd.DatetimeIndex(pd.to_datetime(raw[date_col])).normalize()
    close = None
    returns = None
    if "close" in cols:
        close = pd.Series(pd.to_numeric(raw[cols["close"]], errors="coerce").to_numpy(), index=index, name="close")
        close = close[~close.index.duplicated(keep="last")].sort_index()
    ret_col = next((cols[k] for k in ("returns", "return", "pct_chg") if k in cols), None)
    if ret_col is not None:
        returns = pd.Series(pd.to_numeric(raw[ret_col], errors="coerce").to_numpy(), index=index, name="return")
        returns = returns[~returns.index.duplicated(keep="last")].sort_index()
        if ret_col == cols.get("pct_chg") and returns.abs().median() > 1:
            returns = returns / 100.0
    if close is None and returns is None:
        raise ValueError(f"{path} 需要 close 或 returns 列")
    return close, returns


def _builtin_sample_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample"


def ensure_builtin_sample(data_dir: PathLike) -> Path:
    """仓库内的 data/sample 不预存文件。目录缺失时按同一套规则现场生成。"""
    path = Path(data_dir)
    sample_dir = _builtin_sample_dir()
    if path.resolve() != sample_dir.resolve():
        return path
    if (sample_dir / "close.csv").is_file() and (sample_dir / "alpha.csv").is_file():
        return sample_dir
    from pipeline.sample_data import dump_sample_data_dir

    dump_sample_data_dir(sample_dir)
    return sample_dir


def market_data_from_dir(data_dir: PathLike) -> MarketData:
    data_dir = ensure_builtin_sample(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"找不到数据目录: {data_dir}")

    loaded = {}
    for key, names in PANEL_FILES.items():
        path = _find_file(data_dir, names)
        if path is None:
            if key in OPTIONAL_PANELS:
                loaded[key] = None
                continue
            raise FileNotFoundError(f"数据目录缺少 {key}，候选文件: {names}")
        loaded[key] = load_panel_frame(path, value_name=key)

    industry_path = _find_file(data_dir, ("industry.csv", "industry.parquet", "industry.xlsx", "行业.csv"))
    weights_path = _find_file(
        data_dir,
        ("industry_weights.csv", "industry_weights.parquet", "industry_weight.csv", "行业权重.csv"),
    )
    if industry_path is None or weights_path is None:
        raise FileNotFoundError("数据目录需要 industry.csv 和 industry_weights.csv")

    calendar = load_calendar(data_dir, loaded["returns"].index)
    rf_path = _find_file(data_dir, ("risk_free.csv",))
    risk_free = None
    if rf_path is not None:
        raw = _read_table(rf_path)
        risk_free = pd.Series(
            pd.to_numeric(raw.iloc[:, 1] if raw.shape[1] > 1 else raw.iloc[:, 0], errors="coerce").to_numpy(),
            index=pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0])).normalize(),
        )
    benchmark_close, _official_return = load_benchmark_index(data_dir)
    benchmark_return = load_benchmark_returns(data_dir)
    if benchmark_return is None and loaded["benchmark_weight"] is not None:
        from pipeline.align import constituent_benchmark_returns

        benchmark_return = constituent_benchmark_returns(
            loaded["benchmark_weight"],
            loaded["returns"],
            loaded["suspended"],
        )

    return MarketData(
        calendar=calendar,
        close=loaded["close"],
        returns=loaded["returns"],
        alpha=loaded["alpha"],
        market_cap=loaded["market_cap"],
        industry=load_industry(industry_path),
        industry_weights=load_industry_weights(weights_path),
        turnover=loaded["turnover"],
        volume=loaded["volume"],
        shares_outstanding=loaded["shares_outstanding"],
        volatility=loaded["volatility"],
        limit_status=loaded["limit_status"],
        suspended=loaded["suspended"],
        preclose=loaded["preclose"],
        vwap=loaded["vwap"],
        limit_status_allday=loaded["limit_status_allday"],
        benchmark_weight=loaded["benchmark_weight"],
        benchmark_close=benchmark_close,
        benchmark_return=benchmark_return,
        existing_factors=load_existing_factors(data_dir),
        risk_free=risk_free,
        listing_days=loaded["listing_days"],
        is_st=loaded["is_st"],
        fundamental_descriptors=load_fundamental_descriptors(data_dir),
        cne5_styles=load_cne5_styles(data_dir),
        risk_cache_dir=str(data_dir / "risk_cache"),
    )


def market_data_from_mapping(mapping: Mapping[str, Any]) -> MarketData:
    if isinstance(mapping, MarketData):
        return mapping
    required = ["close", "returns", "alpha", "market_cap", "industry", "industry_weights"]
    missing = [key for key in required if key not in mapping]
    if missing:
        raise KeyError(f"输入缺少字段: {missing}")

    returns = load_panel_frame(mapping["returns"], value_name="returns")
    calendar = mapping.get("calendar", returns.index)
    existing = mapping.get("existing_factors") or {}
    existing_panels = {str(k): load_panel_frame(v, value_name=str(k)) for k, v in dict(existing).items()}

    def _opt(key, value_name=None):
        if key not in mapping or mapping[key] is None:
            return None
        return load_panel_frame(mapping[key], value_name=value_name or key)

    risk_free = mapping.get("risk_free")
    if risk_free is not None and not isinstance(risk_free, pd.Series):
        risk_free = pd.Series(risk_free)

    return MarketData(
        calendar=pd.DatetimeIndex(pd.to_datetime(calendar)).normalize(),
        close=load_panel_frame(mapping["close"], value_name="close"),
        returns=returns,
        alpha=load_panel_frame(mapping["alpha"], value_name="alpha"),
        market_cap=load_panel_frame(mapping["market_cap"], value_name="market_cap"),
        industry=load_industry(mapping["industry"]),
        industry_weights=load_industry_weights(mapping["industry_weights"]),
        turnover=_opt("turnover"),
        volume=_opt("volume"),
        shares_outstanding=_opt("shares_outstanding"),
        volatility=_opt("volatility"),
        limit_status=_opt("limit_status"),
        suspended=_opt("suspended"),
        preclose=_opt("preclose"),
        vwap=_opt("vwap"),
        limit_status_allday=_opt("limit_status_allday"),
        benchmark_weight=_opt("benchmark_weight"),
        benchmark_close=None
        if mapping.get("benchmark_close") is None
        else pd.Series(mapping["benchmark_close"]),
        benchmark_return=None
        if mapping.get("benchmark_return") is None
        else pd.Series(mapping["benchmark_return"]),
        existing_factors=existing_panels,
        risk_free=risk_free,
        listing_days=_opt("listing_days"),
        is_st=mapping.get("is_st"),
        fundamental_descriptors=mapping.get("fundamental_descriptors"),
        provided_risk=mapping.get("provided_risk"),
        cne5_styles=mapping.get("cne5_styles"),
        risk_cache_dir=mapping.get("risk_cache_dir"),
        codes=mapping.get("codes"),
    )


def as_market_data(data: Union[MarketData, Mapping[str, Any], PathLike]) -> MarketData:
    if isinstance(data, MarketData):
        return data
    if isinstance(data, (str, Path)):
        return market_data_from_dir(data)
    if isinstance(data, Mapping):
        return market_data_from_mapping(data)
    raise TypeError("data 必须是 MarketData、字段字典或数据目录")
