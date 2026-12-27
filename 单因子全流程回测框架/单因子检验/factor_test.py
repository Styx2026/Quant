# -*- coding: utf-8 -*-
"""
单因子检验程序。

口径摘要
--------
1. 信号日 T 生成因子；T+delay 收盘买入；T+delay+HORIZON_DAYS 收盘卖出。
2. 因子缺失的股票不填充，不进入后续任何计算。
3. 全市场计算 IC / ICIR / RankIC / RankICIR / 胜率 / t 值。ICIR 与 RankICIR 按信号间隔年化。
4. 持有起点路径稳健性：主路径为输入信号日；滞后 k 日路径把信号日、
   换仓日和持仓起止都整体后移 k 个交易日，k=1 至 HORIZON_DAYS-1。
   每条路径用该路径自己的信号日因子做全股票池 IC 检验。
   分层回测只在主路径上进行。
5. 分层：全市场按因子从高到低分为十层；每层行业权重对齐输入的行业权重基准，
   同一行业内个股等权。第一组为因子最高组，多空 = 第一组 - 第十组。
6. 若信号间隔短于持仓期，净值按重叠组合（各期信号等权叠加）计算。
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

TRADING_DAYS_PER_YEAR = 252
N_GROUPS_DEFAULT = 10
MIN_STOCKS_IC = 8
MIN_STOCKS_LAYER_IC = 5

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# 字体与绘图
# ---------------------------------------------------------------------------

def _setup_chinese_font() -> None:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


# ---------------------------------------------------------------------------
# 数据读取与对齐
# ---------------------------------------------------------------------------

def _to_datetime_index(idx: Iterable) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(idx))).normalize()


CODE_COL_CANDIDATES = ["code", "stock", "symbol", "ticker", "sec_code", "股票", "代码"]


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].replace("-", "").isdigit():
        text = text[:-2]
    return text


def unify_code_index(target: pd.Index, reference: pd.Index) -> pd.Index:
    """把股票代码对齐到参考代码。兼容 1 与 000001 这类前导零差异。"""
    target = pd.Index([normalize_code(x) for x in target])
    reference = pd.Index([normalize_code(x) for x in reference])
    if len(target.intersection(reference)) > 0:
        return target
    ref_map = {}
    for code in reference:
        if code.isdigit():
            ref_map.setdefault(code.lstrip("0") or "0", code)
    mapped = []
    for code in target:
        if code.isdigit():
            mapped.append(ref_map.get(code.lstrip("0") or "0", code))
        else:
            mapped.append(code)
    return pd.Index(mapped)


def read_table(path: PathLike) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        preview = pd.read_csv(path, nrows=0)
        dtype = {}
        for col in preview.columns:
            if str(col).strip().lower() in CODE_COL_CANDIDATES:
                dtype[col] = str
        return pd.read_csv(path, dtype=dtype) if dtype else pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        preview = pd.read_excel(path, nrows=0)
        dtype = {}
        for col in preview.columns:
            if str(col).strip().lower() in CODE_COL_CANDIDATES:
                dtype[col] = str
        return pd.read_excel(path, dtype=dtype) if dtype else pd.read_excel(path)
    if suffix in {".parquet"}:
        return pd.read_parquet(path)
    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if isinstance(obj, pd.Series):
            return obj.to_frame()
        if isinstance(obj, pd.DataFrame):
            return obj
        raise TypeError(f"不支持的 pickle 对象类型: {type(obj)}")
    raise ValueError(f"不支持的文件格式: {path}")


def _looks_like_date_series(s: pd.Series) -> bool:
    parsed = pd.to_datetime(s, errors="coerce")
    return parsed.notna().mean() >= 0.8


def load_panel(path: PathLike, value_name: str = "value") -> pd.DataFrame:
    """
    读取宽表或长表，返回 index=日期, columns=股票代码 的面板。

    宽表：第一列为日期，其余列为股票。
    长表：至少包含 date/trade_date、code/stock/symbol 以及数值列。
    """
    raw = read_table(path)
    if raw.empty:
        raise ValueError(f"{path} 为空")

    cols_lower = {c: str(c).strip().lower() for c in raw.columns}
    raw = raw.rename(columns=cols_lower)

    date_keys = ["date", "trade_date", "datetime", "time", "日期"]
    code_keys = ["code", "stock", "symbol", "ticker", "sec_code", "股票", "代码"]
    value_keys = [value_name, "value", "alpha", "factor", "ret", "return", "returns",
                  "close", "price", "mktcap", "market_cap", "cap", "数值"]

    date_col = next((c for c in date_keys if c in raw.columns), None)
    code_col = next((c for c in code_keys if c in raw.columns), None)

    if date_col and code_col:
        val_col = next((c for c in value_keys if c in raw.columns and c not in {date_col, code_col}), None)
        if val_col is None:
            remain = [c for c in raw.columns if c not in {date_col, code_col}]
            if len(remain) != 1:
                raise ValueError(f"{path} 长表无法识别数值列，当前列: {list(raw.columns)}")
            val_col = remain[0]
        panel = raw.pivot(index=date_col, columns=code_col, values=val_col)
    elif isinstance(raw.index, pd.DatetimeIndex) or str(raw.index.name or "").strip().lower() in date_keys:
        panel = raw.copy()
        panel.columns = [str(c) for c in panel.columns]
    else:
        first = raw.columns[0]
        if _looks_like_date_series(raw[first]) or str(first).lower() in {"unnamed: 0", "index"}:
            panel = raw.set_index(first)
        else:
            # 可能已经是日期索引被读成普通列
            panel = raw.set_index(raw.columns[0])
        panel.columns = [str(c) for c in panel.columns]

    panel.index = _to_datetime_index(panel.index)
    panel = panel.sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]
    panel.columns = [normalize_code(c) for c in panel.columns]
    panel = panel.apply(pd.to_numeric, errors="coerce")
    return panel


def load_signal_dates(path: Optional[PathLike], alpha: pd.DataFrame) -> pd.DatetimeIndex:
    if path is None:
        dates = pd.DatetimeIndex(alpha.index).unique().sort_values()
        return dates
    raw = read_table(path)
    if raw.shape[1] == 1:
        s = raw.iloc[:, 0]
    else:
        cols_lower = {c: str(c).strip().lower() for c in raw.columns}
        raw = raw.rename(columns=cols_lower)
        date_col = next((c for c in ["date", "trade_date", "signal_date", "日期"] if c in raw.columns), raw.columns[0])
        s = raw[date_col]
    dates = pd.DatetimeIndex(pd.to_datetime(s, errors="coerce")).dropna().unique().sort_values()
    if len(dates) == 0:
        raise ValueError("信号日期为空")
    return dates.normalize()


def load_industry(path: PathLike) -> Union[pd.Series, pd.DataFrame]:
    """
    行业分类：
    - 静态：两列 code, industry
    - 时变宽表：日期 x 股票
    - 时变长表：date, code, industry
    """
    raw = read_table(path)
    cols_lower = {c: str(c).strip().lower() for c in raw.columns}
    raw = raw.rename(columns=cols_lower)

    date_keys = ["date", "trade_date", "日期"]
    code_keys = ["code", "stock", "symbol", "ticker", "股票", "代码"]
    ind_keys = ["industry", "ind", "sector", "行业"]

    date_col = next((c for c in date_keys if c in raw.columns), None)
    code_col = next((c for c in code_keys if c in raw.columns), None)
    ind_col = next((c for c in ind_keys if c in raw.columns), None)

    if date_col and code_col and ind_col:
        panel = raw.pivot(index=date_col, columns=code_col, values=ind_col)
        panel.index = _to_datetime_index(panel.index)
        panel.columns = [normalize_code(c) for c in panel.columns]
        return panel.sort_index()

    if code_col and ind_col and date_col is None:
        s = raw.drop_duplicates(code_col).set_index(code_col)[ind_col]
        s.index = pd.Index([normalize_code(x) for x in s.index])
        return s.astype(str)

    # 宽表
    if isinstance(raw.index, pd.DatetimeIndex) or str(raw.index.name or "").strip().lower() in date_keys:
        panel = raw.copy()
    else:
        first = raw.columns[0]
        panel = raw.set_index(first)
    if _looks_like_date_series(pd.Series(panel.index)):
        panel.index = _to_datetime_index(panel.index)
        panel.columns = [normalize_code(c) for c in panel.columns]
        return panel.sort_index()

    raise ValueError(
        f"{path} 无法识别行业分类格式。请使用 (code, industry) 或 (date, code, industry) 或日期宽表。"
    )


def load_industry_weights(path: PathLike) -> Union[pd.Series, pd.DataFrame]:
    """
    行业权重基准：
    - 静态：industry, weight
    - 时变宽表：日期 x 行业
    - 时变长表：date, industry, weight
    """
    raw = read_table(path)
    cols_lower = {c: str(c).strip().lower() for c in raw.columns}
    raw = raw.rename(columns=cols_lower)

    date_keys = ["date", "trade_date", "日期"]
    ind_keys = ["industry", "ind", "sector", "行业"]
    w_keys = ["weight", "w", "wt", "权重"]

    date_col = next((c for c in date_keys if c in raw.columns), None)
    ind_col = next((c for c in ind_keys if c in raw.columns), None)
    w_col = next((c for c in w_keys if c in raw.columns), None)

    if date_col and ind_col and w_col:
        panel = raw.pivot(index=date_col, columns=ind_col, values=w_col)
        panel.index = _to_datetime_index(panel.index)
        panel.columns = [str(c) for c in panel.columns]
        return panel.sort_index().apply(pd.to_numeric, errors="coerce")

    if ind_col and w_col and date_col is None:
        s = raw.drop_duplicates(ind_col).set_index(ind_col)[w_col]
        s.index = s.index.astype(str)
        return pd.to_numeric(s, errors="coerce")

    if isinstance(raw.index, pd.DatetimeIndex) or str(raw.index.name or "").strip().lower() in date_keys:
        panel = raw.copy()
    else:
        first = raw.columns[0]
        panel = raw.set_index(first)
    if _looks_like_date_series(pd.Series(panel.index)):
        panel.index = _to_datetime_index(panel.index)
        panel.columns = [str(c) for c in panel.columns]
        return panel.sort_index().apply(pd.to_numeric, errors="coerce")

    # 静态宽表：一行权重
    if panel.shape[0] == 1:
        s = panel.iloc[0]
        s.index = s.index.astype(str)
        return pd.to_numeric(s, errors="coerce")

    raise ValueError(
        f"{path} 无法识别行业权重格式。请使用 (industry, weight) 或 (date, industry, weight) 或日期宽表。"
    )


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_index().astype(float)
    rets = prices.pct_change()
    return rets


def align_calendar(*panels: pd.DataFrame) -> pd.DatetimeIndex:
    idx = panels[0].index
    for p in panels[1:]:
        idx = idx.union(p.index)
    return pd.DatetimeIndex(idx).sort_values()


def map_to_trading_day(calendar: pd.DatetimeIndex, dates: Sequence[pd.Timestamp]) -> pd.DatetimeIndex:
    """将日期映射到不超过该日的最近交易日。"""
    cal = pd.DatetimeIndex(calendar).sort_values()
    mapped = []
    for d in dates:
        d = pd.Timestamp(d).normalize()
        pos = cal.searchsorted(d, side="right") - 1
        if pos < 0:
            mapped.append(pd.NaT)
        else:
            mapped.append(cal[pos])
    return pd.DatetimeIndex(mapped)


def shift_trading_day(calendar: pd.DatetimeIndex, date: pd.Timestamp, n: int) -> Optional[pd.Timestamp]:
    cal = calendar
    date = pd.Timestamp(date).normalize()
    pos = cal.searchsorted(date, side="left")
    if pos >= len(cal) or cal[pos] != date:
        pos = cal.searchsorted(date, side="right") - 1
        if pos < 0:
            return None
    target = pos + int(n)
    if target < 0 or target >= len(cal):
        return None
    return pd.Timestamp(cal[target])


def asof_row(panel: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """取不超过 date 的最近一行。"""
    if date in panel.index:
        return panel.loc[date]
    pos = panel.index.searchsorted(date, side="right") - 1
    if pos < 0:
        return pd.Series(dtype=float)
    return panel.iloc[pos]


def asof_industry(
    industry: Union[pd.Series, pd.DataFrame],
    date: pd.Timestamp,
) -> pd.Series:
    if isinstance(industry, pd.Series):
        s = industry.copy()
        s.index = s.index.astype(str)
        return s.astype(str)
    row = asof_row(industry, date)
    row.index = row.index.astype(str)
    return row.dropna().astype(str)


def asof_industry_weights(
    weights: Union[pd.Series, pd.DataFrame],
    date: pd.Timestamp,
) -> pd.Series:
    if isinstance(weights, pd.Series):
        s = pd.to_numeric(weights, errors="coerce").dropna()
        s.index = s.index.astype(str)
    else:
        s = asof_row(weights, date)
        s.index = s.index.astype(str)
        s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > 0]
    if s.empty:
        raise ValueError(f"{date.date()} 行业权重基准为空")
    return s / s.sum()


# ---------------------------------------------------------------------------
# 统计量
# ---------------------------------------------------------------------------

def pearson_ic(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if len(df) < MIN_STOCKS_IC or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    r, _ = stats.pearsonr(df["x"].to_numpy(), df["y"].to_numpy())
    return float(r)


def spearman_ic(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if len(df) < MIN_STOCKS_IC or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    r, _ = stats.spearmanr(df["x"].to_numpy(), df["y"].to_numpy())
    return float(r)


def layer_pearson_ic(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if len(df) < MIN_STOCKS_LAYER_IC or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    r, _ = stats.pearsonr(df["x"].to_numpy(), df["y"].to_numpy())
    return float(r)


def layer_spearman_ic(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if len(df) < MIN_STOCKS_LAYER_IC or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    r, _ = stats.spearmanr(df["x"].to_numpy(), df["y"].to_numpy())
    return float(r)


def ic_summary(series: pd.Series) -> Dict[str, float]:
    s = series.dropna()
    n = int(len(s))
    if n == 0:
        return {"mean": np.nan, "std": np.nan, "ir": np.nan, "win_rate": np.nan, "t": np.nan, "n": 0}
    mean = float(s.mean())
    std = float(s.std(ddof=1)) if n > 1 else np.nan
    ir = mean / std if std and std > 0 else np.nan
    win = float((s > 0).mean())
    t = mean / (std / np.sqrt(n)) if std and std > 0 else np.nan
    return {"mean": mean, "std": std, "ir": ir, "win_rate": win, "t": t, "n": n}


def icir_annual_scale(median_gap_days: float) -> float:
    """把单期 ICIR 折成年化 ICIR 的倍数。

    一年按 252 个交易日。信号间隔为 median_gap_days 个交易日时，
    一年的期数为 252 / median_gap_days，年化倍数为该期数的平方根。
    """
    gap = float(median_gap_days)
    if not np.isfinite(gap) or gap <= 0:
        return np.nan
    return float(np.sqrt(TRADING_DAYS_PER_YEAR / gap))


def annualize_icir(ir: float, scale: float) -> float:
    if not np.isfinite(ir) or not np.isfinite(scale):
        return np.nan
    return float(ir) * float(scale)


def newey_west_t(series: pd.Series, lags: int) -> float:
    s = series.dropna().to_numpy(dtype=float)
    n = len(s)
    if n < 3:
        return np.nan
    mu = s.mean()
    e = s - mu
    gamma0 = np.dot(e, e) / n
    var = gamma0
    lags = int(max(0, min(lags, n - 2)))
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = np.dot(e[lag:], e[:-lag]) / n
        var += 2.0 * w * gamma
    if var <= 0:
        return np.nan
    se = np.sqrt(var / n)
    return float(mu / se) if se > 0 else np.nan


def max_drawdown(nav: pd.Series) -> float:
    nav = nav.dropna()
    if nav.empty:
        return np.nan
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return float(dd.min())


def annualized_return(nav: pd.Series) -> float:
    nav = nav.dropna()
    if len(nav) < 2 or nav.iloc[0] <= 0:
        return np.nan
    n = len(nav) - 1
    if n <= 0:
        return np.nan
    total = float(nav.iloc[-1] / nav.iloc[0])
    if total <= 0:
        return np.nan
    return total ** (TRADING_DAYS_PER_YEAR / n) - 1.0


def sharpe_ratio(daily_ret: pd.Series, rf: float = 0.0) -> float:
    r = daily_ret.dropna()
    if len(r) < 2:
        return np.nan
    excess = r - rf / TRADING_DAYS_PER_YEAR
    std = float(excess.std(ddof=1))
    if std <= 0:
        return np.nan
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def compound_return(daily_ret: pd.Series) -> float:
    r = daily_ret.dropna()
    if r.empty:
        return np.nan
    return float((1.0 + r).prod() - 1.0)


# ---------------------------------------------------------------------------
# 组合构建
# ---------------------------------------------------------------------------

def assign_universe_groups(factor: pd.Series, n_groups: int, higher_better: bool) -> pd.Series:
    """全市场按因子分成 n_groups 层。第一组为最优组。"""
    f = factor.dropna()
    n = len(f)
    if n == 0:
        return pd.Series(dtype=int)
    ascending = not higher_better  # rank 1 = 最优
    ranks = f.rank(method="first", ascending=ascending)
    groups = np.ceil(ranks.to_numpy() * n_groups / n).astype(int)
    groups = np.clip(groups, 1, n_groups)
    return pd.Series(groups, index=f.index, dtype=int)


def industry_weighted_equal_stock_weights(
    members: Sequence[str],
    industry: pd.Series,
    industry_w: pd.Series,
) -> pd.Series:
    """
    组内权重：行业权重对齐基准，同一行业内个股等权。
    若某行业在该组无股票，则剔除该行业后对剩余行业权重再归一。
    """
    members = [str(x) for x in members]
    if not members:
        return pd.Series(dtype=float)

    ind = industry.reindex(members).dropna()
    if ind.empty:
        return pd.Series(dtype=float)

    raw = pd.Series(0.0, index=ind.index, dtype=float)
    for name, stocks in ind.groupby(ind).groups.items():
        w_ind = float(industry_w.get(str(name), 0.0))
        stocks = list(stocks)
        if w_ind <= 0 or len(stocks) == 0:
            continue
        raw.loc[stocks] = w_ind / len(stocks)

    total = float(raw.sum())
    if total <= 0:
        # 基准未覆盖这些行业时，退化为组内等权
        raw.loc[:] = 1.0 / len(raw)
        return raw
    return raw / total


def one_way_turnover(w_new: pd.Series, w_old: Optional[pd.Series]) -> float:
    """单边换手率：0.5 * Σ|Δw|。首期相对空仓。"""
    if w_old is None or w_old.empty:
        idx = w_new.index
        w_old = pd.Series(0.0, index=idx)
    idx = w_new.index.union(w_old.index)
    a = w_new.reindex(idx).fillna(0.0)
    b = w_old.reindex(idx).fillna(0.0)
    return float(0.5 * np.abs(a - b).sum())


def weighted_mean_cap(weights: pd.Series, cap: pd.Series) -> float:
    df = pd.concat([weights, cap], axis=1, keys=["w", "cap"]).dropna()
    df = df[df["w"] > 0]
    if df.empty or df["w"].sum() <= 0:
        return np.nan
    w = df["w"] / df["w"].sum()
    return float((w * df["cap"]).sum())


# ---------------------------------------------------------------------------
# 主检验器
# ---------------------------------------------------------------------------

@dataclass
class FactorTestResult:
    table1: pd.DataFrame
    table2: pd.DataFrame
    table3: pd.DataFrame
    table4: pd.DataFrame
    layer_ic_table: pd.DataFrame
    ic_series: pd.DataFrame
    path_ic_series: pd.DataFrame
    nav: pd.DataFrame
    daily_returns: pd.DataFrame
    group_mktcap: pd.DataFrame
    turnover_g1: pd.Series
    period_returns: pd.DataFrame
    meta: Dict = field(default_factory=dict)


class FactorTester:
    def __init__(
        self,
        alpha: pd.DataFrame,
        returns: pd.DataFrame,
        market_cap: pd.DataFrame,
        industry: Union[pd.Series, pd.DataFrame],
        industry_weights: Union[pd.Series, pd.DataFrame],
        delay: int = 1,
        horizon_days: int = 20,
        signal_dates: Optional[Sequence] = None,
        n_groups: int = N_GROUPS_DEFAULT,
        higher_better: bool = True,
        rf: float = 0.0,
        calendar: Optional[Sequence] = None,
    ):
        if delay < 0:
            raise ValueError("delay 必须 >= 0")
        if horizon_days <= 0:
            raise ValueError("HORIZON_DAYS 必须 > 0")
        if n_groups < 2:
            raise ValueError("分层数必须 >= 2")

        self.delay = int(delay)
        self.horizon_days = int(horizon_days)
        self.n_groups = int(n_groups)
        self.higher_better = bool(higher_better)
        self.rf = float(rf)

        self.alpha = self._normalize_panel(alpha)
        self.returns = self._normalize_panel(returns)
        self.market_cap = self._normalize_panel(market_cap)
        self.industry = industry
        self.industry_weights = industry_weights

        if calendar is None:
            self.calendar = pd.DatetimeIndex(self.returns.index).unique().sort_values()
        else:
            self.calendar = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize().unique().sort_values()
            if len(self.calendar) == 0:
                raise ValueError("交易日历为空")
            # 收益必须落到统一交易日历上，delay / 持仓期才能按交易日平移。
            self.returns = self.returns.reindex(self.calendar)
            self.market_cap = self.market_cap.reindex(self.calendar)
        if signal_dates is None:
            raw_dates = pd.DatetimeIndex(self.alpha.index)
        else:
            raw_dates = pd.DatetimeIndex(pd.to_datetime(list(signal_dates))).normalize()
        mapped = map_to_trading_day(self.calendar, raw_dates)
        self._alpha_lookup = {}
        mapped_dates = []
        for raw, mapped_dt in zip(raw_dates, mapped):
            if pd.isna(mapped_dt):
                continue
            mapped_dt = pd.Timestamp(mapped_dt)
            raw = pd.Timestamp(raw).normalize()
            # 同一交易日只保留最后一次映射；因子优先取原始信号日截面
            self._alpha_lookup[mapped_dt] = raw
            mapped_dates.append(mapped_dt)
        self.signal_dates = pd.DatetimeIndex(mapped_dates).unique().sort_values()
        if len(self.signal_dates) == 0:
            raise ValueError("没有可用的信号日期（无法映射到收益日历）")

        # 对齐股票池
        self.alpha.columns = pd.Index([normalize_code(x) for x in self.alpha.columns])
        self.returns.columns = pd.Index([normalize_code(x) for x in self.returns.columns])
        self.market_cap.columns = pd.Index([normalize_code(x) for x in self.market_cap.columns])
        stocks = self.alpha.columns.intersection(self.returns.columns)
        if len(stocks) == 0:
            # 兼容 1 与 000001
            mapped_alpha = unify_code_index(self.alpha.columns, self.returns.columns)
            self.alpha.columns = mapped_alpha
            stocks = self.alpha.columns.intersection(self.returns.columns)
        if len(stocks) == 0:
            raise ValueError("alpha 与收益序列没有共同股票代码")
        self.stocks = pd.Index([normalize_code(x) for x in stocks])
        self.market_cap = self.market_cap.reindex(columns=self.stocks)
        if isinstance(self.industry, pd.Series):
            self.industry = self.industry.copy()
            self.industry.index = unify_code_index(self.industry.index, self.stocks)
        else:
            self.industry = self.industry.copy()
            self.industry.columns = unify_code_index(self.industry.columns, self.stocks)

    @staticmethod
    def _normalize_panel(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.index = _to_datetime_index(out.index)
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        out.columns = [str(c) for c in out.columns]
        return out.apply(pd.to_numeric, errors="coerce")

    def _alpha_on(self, date: pd.Timestamp) -> pd.Series:
        # 因子缺失不向前填充：只取该信号日（或其映射前的原始日期）截面
        candidates = []
        raw = self._alpha_lookup.get(pd.Timestamp(date))
        if raw is not None:
            candidates.append(raw)
        candidates.append(pd.Timestamp(date))
        row = None
        for dt in candidates:
            if dt in self.alpha.index:
                row = self.alpha.loc[dt]
                break
        if row is None:
            return pd.Series(dtype=float)
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        row.index = row.index.astype(str)
        return pd.to_numeric(row, errors="coerce")

    def _forward_return(self, buy_date: pd.Timestamp, sell_date: pd.Timestamp) -> pd.Series:
        """买入日收盘到卖出日收盘的持有期收益。"""
        rets = self.returns.loc[(self.returns.index > buy_date) & (self.returns.index <= sell_date)]
        if rets.empty:
            return pd.Series(dtype=float)
        # 持有期内任一日收益缺失，则该股票持有期收益记为缺失
        valid = rets.notna().all(axis=0)
        compounded = (1.0 + rets).prod(axis=0) - 1.0
        compounded = compounded.where(valid)
        compounded.index = compounded.index.astype(str)
        return compounded

    def _median_signal_gap(self) -> float:
        if len(self.signal_dates) < 2:
            return float(self.horizon_days)
        locs = [self.calendar.searchsorted(d) for d in self.signal_dates]
        gaps = np.diff(locs)
        gaps = gaps[gaps > 0]
        if len(gaps) == 0:
            return float(self.horizon_days)
        return float(np.median(gaps))

    def _path_signal_date(self, signal_date: pd.Timestamp, lag: int) -> Optional[pd.Timestamp]:
        """滞后 k 日路径的信号日：主路径信号日再向后平移 k 个交易日。"""
        if int(lag) == 0:
            return pd.Timestamp(signal_date).normalize()
        return shift_trading_day(self.calendar, signal_date, int(lag))

    def _holding_window(
        self, signal_date: pd.Timestamp
    ) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
        """给定该路径自己的信号日，返回买入日和卖出日。"""
        buy_date = shift_trading_day(self.calendar, signal_date, self.delay)
        if buy_date is None:
            return None
        sell_date = shift_trading_day(self.calendar, buy_date, self.horizon_days)
        if sell_date is None:
            return None
        return buy_date, sell_date

    def _prepare_universe(
        self, signal_date: pd.Timestamp, lag: int = 0
    ) -> Optional[Dict]:
        """
        构造某一主路径信号日、某一滞后路径上的有效股票池。
        滞后 k 日时，信号日、因子、行业、市值和持仓窗口都改用 T+k。
        因子缺失不填充。
        """
        path_signal = self._path_signal_date(signal_date, lag)
        if path_signal is None:
            return None
        window = self._holding_window(path_signal)
        if window is None:
            return None
        buy_date, sell_date = window

        alpha_cs = self._alpha_on(path_signal)
        if alpha_cs.empty:
            return None
        alpha_cs = alpha_cs.reindex(self.stocks).dropna()
        if alpha_cs.empty:
            return None

        fwd = self._forward_return(buy_date, sell_date).reindex(alpha_cs.index)
        industry_cs = asof_industry(self.industry, path_signal).reindex(alpha_cs.index)
        cap_cs = asof_row(self.market_cap, path_signal)
        cap_cs.index = cap_cs.index.astype(str)
        cap_cs = pd.to_numeric(cap_cs.reindex(alpha_cs.index), errors="coerce")

        valid = alpha_cs.notna() & industry_cs.notna() & fwd.notna()
        alpha_v = alpha_cs[valid]
        fwd_v = fwd[valid]
        ind_v = industry_cs[valid].astype(str)
        cap_v = cap_cs[valid]
        if len(alpha_v) < max(MIN_STOCKS_IC, self.n_groups):
            return None
        try:
            ind_w = asof_industry_weights(self.industry_weights, path_signal)
        except ValueError:
            return None
        return {
            "signal_date": pd.Timestamp(signal_date).normalize(),
            "path_signal_date": path_signal,
            "buy_date": buy_date,
            "sell_date": sell_date,
            "lag": int(lag),
            "alpha": alpha_v,
            "fwd": fwd_v,
            "industry": ind_v,
            "cap": cap_v,
            "industry_weights": ind_w,
        }

    def _universe_ic_series(self, lag: int = 0) -> pd.DataFrame:
        records = []
        for signal_date in self.signal_dates:
            snap = self._prepare_universe(signal_date, lag=lag)
            if snap is None:
                continue
            records.append(
                {
                    "signal_date": snap["signal_date"],
                    "buy_date": snap["buy_date"],
                    "sell_date": snap["sell_date"],
                    "n_stocks": int(len(snap["alpha"])),
                    "IC": pearson_ic(snap["alpha"], snap["fwd"]),
                    "RankIC": spearman_ic(snap["alpha"], snap["fwd"]),
                }
            )
        if not records:
            return pd.DataFrame(columns=["buy_date", "sell_date", "n_stocks", "IC", "RankIC"])
        return pd.DataFrame(records).set_index("signal_date").sort_index()

    def _path_t_value(self, rankic: pd.Series) -> Tuple[float, str]:
        gap = self._median_signal_gap()
        overlap = gap < self.horizon_days
        nw_lags = int(max(0, np.ceil(self.horizon_days / max(gap, 1.0)) - 1)) if overlap else 0
        if overlap and nw_lags > 0:
            return newey_west_t(rankic, nw_lags), f"Newey-West(lag={nw_lags})"
        return ic_summary(rankic)["t"], "RankIC普通t值"

    def _build_table4(self, path_ic_map: Dict[int, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        for lag in range(0, self.horizon_days):
            ic_series = path_ic_map.get(lag, pd.DataFrame())
            if ic_series is None or ic_series.empty:
                rows.append(
                    {
                        "路径": "主路径" if lag == 0 else f"滞后{lag}日",
                        "滞后天数": lag,
                        "IC": np.nan,
                        "ICIR": np.nan,
                        "RankIC": np.nan,
                        "RankICIR": np.nan,
                        "胜率": np.nan,
                        "t值": np.nan,
                        "样本期数": 0,
                        "t值_方法": "",
                    }
                )
                continue
            ic_s = ic_summary(ic_series["IC"])
            ric_s = ic_summary(ic_series["RankIC"])
            scale = icir_annual_scale(self._median_signal_gap())
            t_val, t_method = self._path_t_value(ic_series["RankIC"])
            rows.append(
                {
                    "路径": "主路径" if lag == 0 else f"滞后{lag}日",
                    "滞后天数": lag,
                    "IC": ic_s["mean"],
                    "ICIR": annualize_icir(ic_s["ir"], scale),
                    "RankIC": ric_s["mean"],
                    "RankICIR": annualize_icir(ric_s["ir"], scale),
                    "胜率": ric_s["win_rate"],
                    "t值": t_val,
                    "样本期数": ric_s["n"],
                    "t值_方法": t_method,
                }
            )
        table = pd.DataFrame(rows).set_index("路径")
        metric_cols = ["IC", "ICIR", "RankIC", "RankICIR", "胜率", "t值"]
        path_only = table.loc[table["样本期数"] > 0, metric_cols]
        summary = pd.DataFrame(
            [
                {**path_only.mean().to_dict(), "滞后天数": np.nan, "样本期数": int(path_only.shape[0]), "t值_方法": "各路径指标均值"},
                {**path_only.std(ddof=1).to_dict(), "滞后天数": np.nan, "样本期数": int(path_only.shape[0]), "t值_方法": "各路径指标标准差"},
            ],
            index=["各路径均值", "各路径标准差"],
        )
        return pd.concat([table, summary])

    def run(self) -> FactorTestResult:
        n_groups = self.n_groups
        records_ic = []
        layer_ic_records = []
        period_ret_records = []
        cap_records = []
        turnover_records = []
        books: List[Dict] = []
        main_snapshots: List[Dict] = []

        prev_g1_w: Optional[pd.Series] = None
        skipped = 0

        # 1) 主路径：全股票池检验
        for signal_date in self.signal_dates:
            snap = self._prepare_universe(signal_date, lag=0)
            if snap is None:
                skipped += 1
                continue

            alpha_v = snap["alpha"]
            fwd_v = snap["fwd"]
            records_ic.append(
                {
                    "signal_date": snap["signal_date"],
                    "buy_date": snap["buy_date"],
                    "sell_date": snap["sell_date"],
                    "n_stocks": int(len(alpha_v)),
                    "IC": pearson_ic(alpha_v, fwd_v),
                    "RankIC": spearman_ic(alpha_v, fwd_v),
                }
            )
            main_snapshots.append(snap)

        if not records_ic:
            raise RuntimeError("没有成功计算任何一期信号，请检查日期、delay、持仓期与数据覆盖。")

        ic_series = pd.DataFrame(records_ic).set_index("signal_date").sort_index()

        # 2) 持有起点路径稳健性：主路径 + 滞后 1..HORIZON_DAYS-1
        path_ic_map: Dict[int, pd.DataFrame] = {0: ic_series}
        path_ic_frames = []
        main_path_ic = ic_series[["IC", "RankIC"]].copy()
        main_path_ic.columns = ["主路径_IC", "主路径_RankIC"]
        path_ic_frames.append(main_path_ic)
        for lag in range(1, self.horizon_days):
            lag_ic = self._universe_ic_series(lag=lag)
            path_ic_map[lag] = lag_ic
            if not lag_ic.empty:
                tmp = lag_ic[["IC", "RankIC"]].copy()
                tmp.columns = [f"滞后{lag}日_IC", f"滞后{lag}日_RankIC"]
                path_ic_frames.append(tmp)
        path_ic_series = pd.concat(path_ic_frames, axis=1).sort_index()
        table4 = self._build_table4(path_ic_map)

        # 3) 仅主路径进入分层回测
        for snap in main_snapshots:
            signal_date = snap["signal_date"]
            alpha_v = snap["alpha"]
            fwd_v = snap["fwd"]
            ind_v = snap["industry"]
            cap_v = snap["cap"]
            ind_w = snap["industry_weights"]

            groups = assign_universe_groups(alpha_v, n_groups, self.higher_better)
            group_weights: Dict[int, pd.Series] = {}
            period_row = {
                "signal_date": signal_date,
                "buy_date": snap["buy_date"],
                "sell_date": snap["sell_date"],
            }
            cap_row = {"signal_date": signal_date}
            layer_ic_row = {"signal_date": signal_date}

            for g in range(1, n_groups + 1):
                members = groups[groups == g].index.tolist()
                w = industry_weighted_equal_stock_weights(members, ind_v, ind_w)
                group_weights[g] = w
                if w.empty:
                    period_row[f"G{g}"] = np.nan
                    cap_row[f"G{g}"] = np.nan
                    layer_ic_row[f"G{g}_IC"] = np.nan
                    layer_ic_row[f"G{g}_RankIC"] = np.nan
                    continue
                period_row[f"G{g}"] = float((w * fwd_v.reindex(w.index)).sum())
                cap_row[f"G{g}"] = weighted_mean_cap(w, cap_v)
                layer_ic_row[f"G{g}_IC"] = layer_pearson_ic(alpha_v.reindex(w.index), fwd_v.reindex(w.index))
                layer_ic_row[f"G{g}_RankIC"] = layer_spearman_ic(alpha_v.reindex(w.index), fwd_v.reindex(w.index))

            # 基准：当期有效股票池，行业权重=基准，行业内等权
            bench_w = industry_weighted_equal_stock_weights(alpha_v.index.tolist(), ind_v, ind_w)
            period_row["benchmark"] = float((bench_w * fwd_v.reindex(bench_w.index)).sum()) if not bench_w.empty else np.nan
            period_row["long_short"] = (
                period_row["G1"] - period_row[f"G{n_groups}"]
                if pd.notna(period_row.get("G1")) and pd.notna(period_row.get(f"G{n_groups}"))
                else np.nan
            )
            cap_row["benchmark"] = weighted_mean_cap(bench_w, cap_v) if not bench_w.empty else np.nan

            g1_w = group_weights.get(1, pd.Series(dtype=float))
            turnover_records.append(
                {"signal_date": signal_date, "turnover": one_way_turnover(g1_w, prev_g1_w)}
            )
            prev_g1_w = g1_w

            period_ret_records.append(period_row)
            cap_records.append(cap_row)
            layer_ic_records.append(layer_ic_row)
            books.append(
                {
                    "signal_date": signal_date,
                    "buy_date": snap["buy_date"],
                    "sell_date": snap["sell_date"],
                    "group_weights": group_weights,
                    "benchmark_weights": bench_w,
                }
            )

        period_returns = pd.DataFrame(period_ret_records).set_index("signal_date").sort_index()
        group_mktcap = pd.DataFrame(cap_records).set_index("signal_date").sort_index()
        turnover_g1 = pd.DataFrame(turnover_records).set_index("signal_date")["turnover"].sort_index()
        layer_ic_ts = pd.DataFrame(layer_ic_records).set_index("signal_date").sort_index()

        nav, daily_rets = self._build_daily_nav(books)
        table1 = self._build_table1(ic_series, nav, daily_rets)
        table2 = self._build_table2(daily_rets)
        table3 = self._build_table3(table2)
        layer_ic_table = self._build_layer_ic_table(layer_ic_ts)

        gap = self._median_signal_gap()
        overlap = gap < self.horizon_days
        nw_lags = int(max(0, np.ceil(self.horizon_days / max(gap, 1.0)) - 1)) if overlap else 0

        meta = {
            "delay": self.delay,
            "horizon_days": self.horizon_days,
            "n_groups": self.n_groups,
            "higher_better": self.higher_better,
            "n_signal_input": int(len(self.signal_dates)),
            "n_signal_used": int(len(ic_series)),
            "n_signal_skipped": int(skipped),
            "median_signal_gap_days": gap,
            "icir_annualized": True,
            "icir_periods_per_year": float(TRADING_DAYS_PER_YEAR / gap) if gap and gap > 0 else np.nan,
            "icir_annual_scale": icir_annual_scale(gap),
            "overlapping": bool(overlap),
            "newey_west_lags": nw_lags,
            "start": str(ic_series.index.min().date()),
            "end": str(ic_series.index.max().date()),
            "n_paths": int(self.horizon_days),
            "path_rankic_mean": float(table4.loc["各路径均值", "RankIC"]) if "各路径均值" in table4.index else np.nan,
            "path_rankic_std": float(table4.loc["各路径标准差", "RankIC"]) if "各路径标准差" in table4.index else np.nan,
        }
        # 若重叠，表1的 t 值改用 Newey-West（RankIC）
        if overlap and nw_lags > 0:
            table1.loc[:, "t值"] = newey_west_t(ic_series["RankIC"], nw_lags)
            table1.loc[:, "t值_普通"] = ic_summary(ic_series["RankIC"])["t"]
            table1.loc[:, "t值_方法"] = f"Newey-West(lag={nw_lags})"
        else:
            table1.loc[:, "t值_普通"] = table1["t值"]
            table1.loc[:, "t值_方法"] = "RankIC普通t值"

        return FactorTestResult(
            table1=table1,
            table2=table2,
            table3=table3,
            table4=table4,
            layer_ic_table=layer_ic_table,
            ic_series=ic_series,
            path_ic_series=path_ic_series,
            nav=nav,
            daily_returns=daily_rets,
            group_mktcap=group_mktcap,
            turnover_g1=turnover_g1,
            period_returns=period_returns,
            meta=meta,
        )

    def _build_daily_nav(self, books: List[Dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        重叠组合日度净值。
        信号在 buy_date 收盘建仓，收益从下一交易日起计，至 sell_date 收盘结束。
        同一日若有多期信号仍在持有，则各期组合等权叠加。
        """
        n_groups = self.n_groups
        cal = self.calendar
        first_buy = min(b["buy_date"] for b in books)
        last_sell = max(b["sell_date"] for b in books)
        days = cal[(cal > first_buy) & (cal <= last_sell)]
        if len(days) == 0:
            raise RuntimeError("持有期日历为空，无法构建净值")

        port_names = [f"G{g}" for g in range(1, n_groups + 1)] + ["long_short", "benchmark"]
        daily = pd.DataFrame(index=days, columns=port_names, dtype=float)

        # 预计算每期买入/卖出在日历上的位置
        loc = {d: i for i, d in enumerate(cal)}

        for dt in days:
            t = loc[dt]
            active = []
            for b in books:
                buy_i = loc[b["buy_date"]]
                sell_i = loc[b["sell_date"]]
                if buy_i < t <= sell_i:
                    active.append(b)
            if not active:
                daily.loc[dt] = 0.0
                continue

            ret_row = self.returns.loc[dt]
            ret_row.index = ret_row.index.astype(str)

            g_rets = []
            for g in range(1, n_groups + 1):
                rs = []
                for b in active:
                    w = b["group_weights"].get(g, pd.Series(dtype=float))
                    rs.append(self._portfolio_daily_return(w, ret_row))
                g_rets.append(np.nanmean(rs) if len(rs) else np.nan)
            bench_rs = [self._portfolio_daily_return(b["benchmark_weights"], ret_row) for b in active]
            bench = np.nanmean(bench_rs) if bench_rs else np.nan
            ls = g_rets[0] - g_rets[-1] if pd.notna(g_rets[0]) and pd.notna(g_rets[-1]) else np.nan

            for i, g in enumerate(range(1, n_groups + 1)):
                daily.loc[dt, f"G{g}"] = g_rets[i]
            daily.loc[dt, "benchmark"] = bench
            daily.loc[dt, "long_short"] = ls

        daily = daily.astype(float).fillna(0.0)
        nav = (1.0 + daily).cumprod()
        # 初始净值 1：在第一笔收益日前插入起点
        start_nav = pd.DataFrame(
            [[1.0] * len(port_names)],
            index=pd.DatetimeIndex([first_buy]),
            columns=port_names,
        )
        nav = pd.concat([start_nav, nav]).sort_index()
        return nav, daily

    @staticmethod
    def _portfolio_daily_return(weights: pd.Series, ret_row: pd.Series) -> float:
        if weights is None or weights.empty:
            return np.nan
        r = ret_row.reindex(weights.index)
        # 停牌或缺失收益：该股票当日收益按 0 处理，权重保留
        r = r.fillna(0.0)
        return float((weights * r).sum())

    def _build_table1(self, ic_series: pd.DataFrame, nav: pd.DataFrame, daily_rets: pd.DataFrame) -> pd.DataFrame:
        ic_s = ic_summary(ic_series["IC"])
        ric_s = ic_summary(ic_series["RankIC"])
        scale = icir_annual_scale(self._median_signal_gap())
        ls_nav = nav["long_short"]
        ls_ret = daily_rets["long_short"]
        row = {
            "IC": ic_s["mean"],
            "ICIR": annualize_icir(ic_s["ir"], scale),
            "RankIC": ric_s["mean"],
            "RankICIR": annualize_icir(ric_s["ir"], scale),
            "胜率": ric_s["win_rate"],
            "t值": ric_s["t"],
            "持仓期年化收益": annualized_return(ls_nav),
            "最大回撤": max_drawdown(ls_nav),
            "夏普比": sharpe_ratio(ls_ret, rf=self.rf),
            "IC胜率": ic_s["win_rate"],
            "IC_t值": ic_s["t"],
            "样本期数": ic_s["n"],
            "第一组年化收益": annualized_return(nav["G1"]),
            "第一组最大回撤": max_drawdown(nav["G1"]),
            "第一组夏普比": sharpe_ratio(daily_rets["G1"], rf=self.rf),
            "基准年化收益": annualized_return(nav["benchmark"]),
        }
        return pd.DataFrame([row], index=["全市场"])

    def _build_table2(self, daily_rets: pd.DataFrame) -> pd.DataFrame:
        cols = [f"G{g}" for g in range(1, self.n_groups + 1)] + ["long_short", "benchmark"]
        years = sorted(daily_rets.index.year.unique())
        rows = []
        for y in years:
            sub = daily_rets.loc[daily_rets.index.year == y, cols]
            rec = {"年份": int(y)}
            for c in cols:
                rec[c] = compound_return(sub[c])
            rows.append(rec)
        # 全样本
        rec = {"年份": "全样本"}
        for c in cols:
            rec[c] = compound_return(daily_rets[c])
        rows.append(rec)
        table = pd.DataFrame(rows).set_index("年份")
        rename = {f"G{g}": f"第{g}组" for g in range(1, self.n_groups + 1)}
        rename.update({"long_short": "多空组合", "benchmark": "基准组合"})
        return table.rename(columns=rename)

    def _build_table3(self, table2: pd.DataFrame) -> pd.DataFrame:
        group_cols = [f"第{g}组" for g in range(1, self.n_groups + 1)]
        ranks = table2[group_cols].rank(axis=1, ascending=False, method="min")
        ranks = ranks.astype("Int64")
        return ranks

    def _build_layer_ic_table(self, layer_ic_ts: pd.DataFrame) -> pd.DataFrame:
        rows = []
        scale = icir_annual_scale(self._median_signal_gap())
        for g in range(1, self.n_groups + 1):
            ic_s = ic_summary(layer_ic_ts[f"G{g}_IC"])
            ric_s = ic_summary(layer_ic_ts[f"G{g}_RankIC"])
            rows.append(
                {
                    "分层": f"第{g}组",
                    "IC": ic_s["mean"],
                    "ICIR": annualize_icir(ic_s["ir"], scale),
                    "RankIC": ric_s["mean"],
                    "RankICIR": annualize_icir(ric_s["ir"], scale),
                    "胜率": ric_s["win_rate"],
                    "t值": ric_s["t"],
                    "样本期数": ric_s["n"],
                }
            )
        return pd.DataFrame(rows).set_index("分层")


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def save_results(result: FactorTestResult, output_dir: PathLike) -> Path:
    _setup_chinese_font()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 表
    result.table1.to_csv(out / "表1_全市场绩效.csv", encoding="utf-8-sig")
    result.table2.to_csv(out / "表2_分层每年收益.csv", encoding="utf-8-sig")
    result.table3.to_csv(out / "表3_分层每年收益排序.csv", encoding="utf-8-sig")
    result.table4.to_csv(out / "表4_持有起点路径稳健性.csv", encoding="utf-8-sig")
    result.layer_ic_table.to_csv(out / "附表_分层IC统计.csv", encoding="utf-8-sig")
    result.ic_series.to_csv(out / "序列_IC.csv", encoding="utf-8-sig")
    result.path_ic_series.to_csv(out / "序列_路径IC.csv", encoding="utf-8-sig")
    result.nav.to_csv(out / "序列_净值.csv", encoding="utf-8-sig")
    result.daily_returns.to_csv(out / "序列_日收益.csv", encoding="utf-8-sig")
    result.group_mktcap.to_csv(out / "序列_分层市值.csv", encoding="utf-8-sig")
    result.turnover_g1.to_csv(out / "序列_第一组换手率.csv", encoding="utf-8-sig")
    result.period_returns.to_csv(out / "序列_持有期收益.csv", encoding="utf-8-sig")

    with pd.ExcelWriter(out / "单因子检验结果.xlsx", engine="openpyxl") as writer:
        result.table1.to_excel(writer, sheet_name="表1_全市场绩效")
        result.table2.to_excel(writer, sheet_name="表2_分层每年收益")
        result.table3.to_excel(writer, sheet_name="表3_分层每年收益排序")
        result.table4.to_excel(writer, sheet_name="表4_路径稳健性")
        result.layer_ic_table.to_excel(writer, sheet_name="附表_分层IC统计")
        result.ic_series.to_excel(writer, sheet_name="序列_IC")
        result.path_ic_series.to_excel(writer, sheet_name="序列_路径IC")
        result.nav.to_excel(writer, sheet_name="序列_净值")
        result.group_mktcap.to_excel(writer, sheet_name="序列_分层市值")
        result.turnover_g1.to_frame("第一组换手率").to_excel(writer, sheet_name="序列_第一组换手率")
        result.period_returns.to_excel(writer, sheet_name="序列_持有期收益")
        pd.Series(result.meta).to_frame("value").to_excel(writer, sheet_name="运行参数")

    with open(out / "运行参数.json", "w", encoding="utf-8") as f:
        json.dump(result.meta, f, ensure_ascii=False, indent=2)

    _plot_rankic(result.ic_series["RankIC"], fig_dir / "图1_RankIC演化.png")
    _plot_nav(result.nav, fig_dir / "图2_分层净值曲线.png")
    _plot_mktcap(result.group_mktcap, fig_dir / "图3_分层平均市值.png")
    _plot_turnover(result.turnover_g1, fig_dir / "图4_第一组换手率.png")
    return out


def _plot_rankic(rankic: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = np.where(rankic.fillna(0) >= 0, "#c0392b", "#2980b9")
    ax.bar(rankic.index, rankic.values, color=colors, width=2.0, alpha=0.85)
    mu = float(rankic.mean())
    ax.axhline(mu, color="#2c3e50", linestyle="--", linewidth=1.2, label=f"均值 {mu:.4f}")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("图1  全股票池 RankIC 随时间演化")
    ax.set_xlabel("信号日期")
    ax.set_ylabel("RankIC")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_nav(nav: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cmap = plt.cm.RdYlGn_r
    n_groups = sum(1 for c in nav.columns if str(c).startswith("G") and str(c)[1:].isdigit())
    for g in range(1, n_groups + 1):
        col = f"G{g}"
        ax.plot(nav.index, nav[col], color=cmap((g - 1) / max(n_groups - 1, 1)), linewidth=1.2, label=f"第{g}组")
    ax.plot(nav.index, nav["benchmark"], color="#7f8c8d", linewidth=1.8, linestyle="--", label="基准组合")
    ax.set_title("图2  十分层、多空组合与基准组合净值曲线")
    ax.set_xlabel("日期")
    ax.set_ylabel("分层与基准净值（初始=1）")

    ax_ls = ax.twinx()
    ax_ls.plot(nav.index, nav["long_short"], color="black", linewidth=2.0, label="多空组合")
    ax_ls.set_ylabel("多空组合净值（初始=1）")
    ax_ls.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    ls_handles, ls_labels = ax_ls.get_legend_handles_labels()
    ax.legend(handles + ls_handles, labels + ls_labels, ncol=4, fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_mktcap(group_mktcap: pd.DataFrame, path: Path) -> None:
    cols = [c for c in group_mktcap.columns if str(c).startswith("G")]
    means = group_mktcap[cols].mean()
    # 若市值量级较大，转为亿元
    scale = 1.0
    ylabel = "平均市值"
    if means.median(skipna=True) > 1e6:
        scale = 1e8
        ylabel = "平均市值（亿元）"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [f"第{c[1:]}组" for c in cols]
    values = means.to_numpy() / scale
    colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(cols)))
    ax.bar(labels, values, color=colors, edgecolor="white")
    ax.set_title("图3  十分层平均市值")
    ax.set_xlabel("分层（第1组为因子最高组）")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_turnover(turnover: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(turnover.index, turnover.values, color="#8e44ad", linewidth=1.3)
    mu = float(turnover.mean())
    ax.axhline(mu, color="#2c3e50", linestyle="--", linewidth=1.2, label=f"均值 {mu:.2%}")
    ax.set_title("图4  第一组换手率随时间演化")
    ax.set_xlabel("信号日期")
    ax.set_ylabel("单边换手率")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def print_summary(result: FactorTestResult) -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x: .6f}")
    print("=" * 72)
    print("单因子检验完成")
    print("=" * 72)
    print("运行参数:")
    for k, v in result.meta.items():
        print(f"  {k}: {v}")
    print("\n表1  全市场绩效")
    print(result.table1.T.to_string(header=False))
    print("\n表2  分层每年收益")
    print(result.table2.to_string())
    print("\n表3  分层每年收益排序（1=当年收益最高）")
    print(result.table3.to_string())
    print("\n表4  持有起点路径稳健性（仅全股票池检验，分层回测仍只用主路径）")
    print(result.table4.to_string())
    print("\n附表  分层 IC 统计")
    print(result.layer_ic_table.to_string())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="单因子检验程序")
    p.add_argument("--signal-dates", type=str, default=None, help="信号生成日期文件；缺省则使用 alpha 的日期索引")
    p.add_argument("--alpha", type=str, required=True, help="因子值文件（宽表或长表）")
    p.add_argument("--returns", type=str, default=None, help="个股日收益序列（小数，如 0.01 表示 1%）")
    p.add_argument("--prices", type=str, default=None, help="个股收盘价序列；若提供则据此计算日收益")
    p.add_argument("--mktcap", type=str, required=True, help="个股市值序列")
    p.add_argument("--industry", type=str, required=True, help="个股行业分类")
    p.add_argument("--industry-weights", type=str, required=True, help="行业权重基准")
    p.add_argument("--delay", type=int, default=1, help="换仓延迟（交易日），默认 1")
    p.add_argument("--horizon", type=int, default=20, help="持仓时间 HORIZON_DAYS，默认 20")
    p.add_argument("--groups", type=int, default=10, help="分层数，默认 10")
    p.add_argument("--higher-better", dest="higher_better", action="store_true", default=True,
                   help="因子越大越好（默认）")
    p.add_argument("--lower-better", dest="higher_better", action="store_false",
                   help="因子越小越好，此时第一组为因子最低组")
    p.add_argument("--rf", type=float, default=0.0, help="年化无风险利率，默认 0")
    p.add_argument("--output", type=str, default="output", help="输出目录")
    return p


def run_from_args(args: argparse.Namespace) -> FactorTestResult:
    alpha = load_panel(args.alpha, value_name="alpha")
    if args.prices:
        prices = load_panel(args.prices, value_name="close")
        returns = prices_to_returns(prices)
    elif args.returns:
        returns = load_panel(args.returns, value_name="return")
    else:
        raise ValueError("必须提供 --returns 或 --prices")
    mktcap = load_panel(args.mktcap, value_name="mktcap")
    industry = load_industry(args.industry)
    industry_weights = load_industry_weights(args.industry_weights)
    signal_dates = load_signal_dates(args.signal_dates, alpha)

    tester = FactorTester(
        alpha=alpha,
        returns=returns,
        market_cap=mktcap,
        industry=industry,
        industry_weights=industry_weights,
        delay=args.delay,
        horizon_days=args.horizon,
        signal_dates=signal_dates,
        n_groups=args.groups,
        higher_better=args.higher_better,
        rf=args.rf,
    )
    result = tester.run()
    out = save_results(result, args.output)
    print_summary(result)
    print(f"\n结果已写入: {out.resolve()}")
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_from_args(args)


if __name__ == "__main__":
    main()
