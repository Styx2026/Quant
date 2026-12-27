#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
因子衰减分析：按截面计算 RankIC(k)，再汇总均值与 RankICIR，并输出衰减图。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import rankdata


DATE_ALIASES = ("date", "trade_date", "datetime", "time", "日期", "交易日")
CODE_ALIASES = ("code", "stock", "symbol", "ticker", "sec_code", "股票代码", "代码")
FACTOR_ALIASES = ("factor", "factor_value", "value", "因子", "因子值")
RETURN_ALIASES = ("ret", "return", "returns", "pct_chg", "收益", "收益率")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="计算因子 RankIC 衰减与 RankICIR，并输出演化图。"
    )
    parser.add_argument("--factor", type=str, help="因子值文件路径（宽表或长表 CSV/Excel）")
    parser.add_argument("--returns", type=str, help="日收益率文件路径（宽表或长表 CSV/Excel）")
    parser.add_argument("--data", type=str, help="同时含因子和收益的长表文件路径")
    parser.add_argument("--kmax", type=int, required=True, help="最大滞后期 kmax，计算 k=1..kmax")
    parser.add_argument("--output", type=str, default="output", help="结果输出目录，默认 output")
    parser.add_argument(
        "--min-obs",
        type=int,
        default=5,
        help="单个截面最少有效股票数，少于此数则该日 RankIC 记为 NaN，默认 5",
    )
    parser.add_argument(
        "--return-mode",
        choices=("point", "cumulative"),
        default="point",
        help="point: 第 t+delay+k 日收益；cumulative: 从 t+delay+1 到 t+delay+k 的累计收益。默认 point",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="换仓延迟（交易日）。delay=0 时 k=1 对应下一交易日；delay=1 时先空过信号后的第 1 个交易日。默认 0",
    )
    parser.add_argument("--start-date", type=str, default=None, help="RankIC 样本起始日，默认用对齐后的首日")
    parser.add_argument("--end-date", type=str, default=None, help="RankIC 样本结束日，默认用对齐后的末日")
    parser.add_argument(
        "--strict-window",
        action="store_true",
        help="只保留持有窗口在 end-date 当天或之前结束的信号，避免半衰期样本用到窗口外收益",
    )
    parser.add_argument("--demo", action="store_true", help="生成示例数据并运行")
    parser.add_argument("--show", action="store_true", help="计算完成后弹出图窗")
    return parser.parse_args()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _find_column(columns, aliases) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    return _normalize_columns(df)


def _looks_like_long(df: pd.DataFrame) -> bool:
    return _find_column(df.columns, DATE_ALIASES) is not None and _find_column(
        df.columns, CODE_ALIASES
    ) is not None


def _to_wide_from_long(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    date_col = _find_column(df.columns, DATE_ALIASES)
    code_col = _find_column(df.columns, CODE_ALIASES)
    if date_col is None or code_col is None:
        raise ValueError("长表需要包含日期列和股票代码列。")
    tmp = df[[date_col, code_col, value_col]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])
    tmp[code_col] = tmp[code_col].astype(str)
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")
    wide = tmp.pivot_table(index=date_col, columns=code_col, values=value_col, aggfunc="last")
    wide.index.name = "date"
    wide.columns.name = "code"
    return wide.sort_index()


def _to_wide_from_wide(df: pd.DataFrame) -> pd.DataFrame:
    date_col = _find_column(df.columns, DATE_ALIASES)
    if date_col is None:
        first = df.columns[0]
        parsed = pd.to_datetime(df[first], errors="coerce")
        if parsed.notna().mean() < 0.8:
            raise ValueError("宽表第一列或名为 date 的列需要是日期。")
        date_col = first
    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])
    tmp = tmp.set_index(date_col)
    tmp.index.name = "date"
    for col in tmp.columns:
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp.columns = tmp.columns.astype(str)
    tmp.columns.name = "code"
    return tmp.sort_index()


def load_panel(path: str | Path, value_aliases=FACTOR_ALIASES) -> pd.DataFrame:
    df = _read_table(path)
    if _looks_like_long(df):
        value_col = _find_column(df.columns, value_aliases)
        if value_col is None:
            skip = {
                _find_column(df.columns, DATE_ALIASES),
                _find_column(df.columns, CODE_ALIASES),
            }
            remain = [c for c in df.columns if c not in skip]
            if len(remain) != 1:
                raise ValueError(f"无法识别 {path} 中的数值列，请使用 factor/ret 等列名。")
            value_col = remain[0]
        return _to_wide_from_long(df, value_col)
    return _to_wide_from_wide(df)


def load_factor_and_returns(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    if args.data:
        df = _read_table(args.data)
        if not _looks_like_long(df):
            raise ValueError("--data 需要长表，且同时包含日期、股票代码、因子值和收益率。")
        factor_col = _find_column(df.columns, FACTOR_ALIASES)
        ret_col = _find_column(df.columns, RETURN_ALIASES)
        if factor_col is None or ret_col is None:
            raise ValueError("--data 需要包含因子列（factor）和收益列（ret/return）。")
        factor = _to_wide_from_long(df, factor_col)
        returns = _to_wide_from_long(df, ret_col)
        return factor, returns

    if not args.factor or not args.returns:
        raise ValueError("请提供 --factor 与 --returns，或提供 --data，或使用 --demo。")
    factor = load_panel(args.factor, FACTOR_ALIASES)
    returns = load_panel(args.returns, RETURN_ALIASES)
    return factor, returns


def align_panels(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    calendar: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把因子和收益对齐到同一交易日历。

    收益日历是交易日基准。不能取因子日期与收益日期的交集后再 shift(-k)，
    否则因子若只在信号日有值，k 会按信号间隔而不是交易日移动。
    """
    factor = factor.copy()
    returns = returns.copy()
    factor.index = pd.DatetimeIndex(pd.to_datetime(factor.index)).normalize()
    returns.index = pd.DatetimeIndex(pd.to_datetime(returns.index)).normalize()
    factor.columns = factor.columns.astype(str)
    returns.columns = returns.columns.astype(str)
    if calendar is None:
        dates = pd.DatetimeIndex(returns.index).unique().sort_values()
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().unique().sort_values()
    codes = factor.columns.intersection(returns.columns)
    if len(dates) == 0:
        raise ValueError("交易日历为空。")
    if len(codes) == 0:
        raise ValueError("因子与收益没有重叠股票代码。")
    if factor.index.intersection(dates).empty:
        raise ValueError("因子与交易日历没有重叠交易日。")
    factor = factor.reindex(index=dates, columns=codes).astype(float)
    returns = returns.reindex(index=dates, columns=codes).astype(float)
    return factor, returns


def future_return_panel(returns: pd.DataFrame, k: int, mode: str, delay: int = 0) -> pd.DataFrame:
    if k < 1:
        raise ValueError("k 必须 >= 1")
    if delay < 0:
        raise ValueError("delay 必须 >= 0")
    if mode == "point":
        # delay=0 时，k=1 对应下一交易日收益；delay=1 时，买入在 t+1 收盘，首笔收益在 t+2。
        return returns.shift(-(delay + k))
    # 买入日 t+delay 收盘之后，累计 t+delay+1 到 t+delay+k 的简单收益
    gross = 1.0 + returns
    acc = None
    for step in range(delay + 1, delay + k + 1):
        piece = gross.shift(-step)
        acc = piece if acc is None else acc * piece
    return acc - 1.0


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    if denom == 0:
        return np.nan
    return float(np.dot(rx, ry) / denom)


def rank_ic_series(
    factor: pd.DataFrame,
    future_ret: pd.DataFrame,
    min_obs: int,
) -> pd.Series:
    dates = factor.index
    f = factor.to_numpy(dtype=float)
    r = future_ret.reindex(index=dates, columns=factor.columns).to_numpy(dtype=float)
    ics = np.full(len(dates), np.nan, dtype=float)
    n_obs = np.zeros(len(dates), dtype=int)

    for i in range(len(dates)):
        mask = np.isfinite(f[i]) & np.isfinite(r[i])
        n = int(mask.sum())
        n_obs[i] = n
        if n < min_obs:
            continue
        ics[i] = spearman_corr(f[i, mask], r[i, mask])

    series = pd.Series(ics, index=dates, name="rankic")
    series.attrs["n_obs"] = pd.Series(n_obs, index=dates, name="n_obs")
    return series


def icir(series: pd.Series) -> float:
    valid = series.dropna()
    if len(valid) < 2:
        return np.nan
    std = float(valid.std(ddof=1))
    if std == 0 or not np.isfinite(std):
        return np.nan
    return float(valid.mean() / std)


def find_half_life(ks: np.ndarray, mean_ics: np.ndarray) -> dict:
    result = {
        "k_half": None,
        "rankic_base": None,
        "rankic_half_target": None,
        "reached": False,
        "note": "",
    }
    if len(ks) == 0 or not np.isfinite(mean_ics[0]) or mean_ics[0] == 0:
        result["note"] = "RankIC(1) 无效或为 0，无法定义 RankIC 半衰期。"
        return result

    base = float(mean_ics[0])
    target = 0.5 * base
    result["rankic_base"] = base
    result["rankic_half_target"] = target

    for i in range(1, len(ks)):
        prev_ic = mean_ics[i - 1]
        curr_ic = mean_ics[i]
        if not (np.isfinite(prev_ic) and np.isfinite(curr_ic)):
            continue
        if base > 0:
            crossed = prev_ic > target >= curr_ic or (prev_ic >= target > curr_ic)
            already = curr_ic <= target
        else:
            crossed = prev_ic < target <= curr_ic or (prev_ic <= target < curr_ic)
            already = curr_ic >= target
        if i == 1 and ((base > 0 and mean_ics[0] <= target) or (base < 0 and mean_ics[0] >= target)):
            result["k_half"] = float(ks[0])
            result["reached"] = True
            return result
        if crossed or already:
            if curr_ic == prev_ic:
                k_half = float(ks[i])
            else:
                frac = (target - prev_ic) / (curr_ic - prev_ic)
                frac = min(max(frac, 0.0), 1.0)
                k_half = float(ks[i - 1] + frac * (ks[i] - ks[i - 1]))
            result["k_half"] = k_half
            result["reached"] = True
            return result

    result["note"] = f"在 k=1..{int(ks[-1])} 内，RankIC 尚未衰减至半衰期阈值。"
    return result


def setup_plot_style() -> None:
    font_candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams["font.family"] = font_name
            plt.rcParams["font.sans-serif"] = [font_name, "Microsoft YaHei", "SimHei", "DejaVu Sans"]
            break
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def plot_rankic_decay(
    summary: pd.DataFrame,
    half_info: dict,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ks = summary["k"].to_numpy()
    ics = summary["mean_rankic"].to_numpy()
    ax.plot(ks, ics, marker="o", linewidth=2, color="#1f4e79", label="RankIC(k)")

    target = half_info.get("rankic_half_target")
    k_half = half_info.get("k_half")
    if target is not None and np.isfinite(target):
        ax.axhline(target, color="#c0392b", linestyle="--", linewidth=1.2, label="半衰期")
    if k_half is not None:
        ax.axvline(k_half, color="#c0392b", linestyle=":", linewidth=1.4)
        y_mark = target if target is not None else 0.0
        ax.scatter([k_half], [y_mark], color="#c0392b", zorder=5, s=46)
        ax.annotate(
            f"RankIC={target:.4f}, k={k_half:.2f}",
            xy=(k_half, y_mark),
            xytext=(8, 12),
            textcoords="offset points",
            color="#c0392b",
            fontsize=10,
        )
    elif half_info.get("note"):
        ax.text(
            0.98,
            0.95,
            half_info["note"],
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#c0392b",
        )

    ax.set_xlabel("滞后期 k（交易日）")
    ax.set_ylabel("RankIC(k)")
    ax.set_title("图一  RankIC 随滞后期 k 的演化")
    ax.set_xticks(ks)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_rankicir_decay(summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ks = summary["k"].to_numpy()
    icirs = summary["rankicir"].to_numpy()
    ax.plot(ks, icirs, marker="o", linewidth=2, color="#0e7c66", label="RankICIR(k)")
    ax.axhline(0, color="#666666", linewidth=1)
    ax.set_xlabel("滞后期 k（交易日）")
    ax.set_ylabel("RankICIR(k)")
    ax.set_title("图二  RankICIR 随滞后期 k 的演化")
    ax.set_xticks(ks)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def make_demo_data(n_dates: int = 260, n_stocks: int = 200, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{i:06d}" for i in range(1, n_stocks + 1)]

    factor = np.zeros((n_dates, n_stocks), dtype=float)
    factor[0] = rng.normal(size=n_stocks)
    for t in range(1, n_dates):
        factor[t] = 0.85 * factor[t - 1] + rng.normal(scale=0.55, size=n_stocks)

    # 因子对未来收益的预测力随滞后期衰减
    rets = rng.normal(scale=0.02, size=(n_dates, n_stocks))
    for t in range(n_dates - 1):
        rets[t + 1] += 0.012 * factor[t]
        if t + 2 < n_dates:
            rets[t + 2] += 0.007 * factor[t]
        if t + 3 < n_dates:
            rets[t + 3] += 0.004 * factor[t]
        if t + 5 < n_dates:
            rets[t + 5] += 0.002 * factor[t]

    # 随机缺失，模拟停牌或因子缺失
    miss_f = rng.random(factor.shape) < 0.03
    miss_r = rng.random(rets.shape) < 0.02
    factor[miss_f] = np.nan
    rets[miss_r] = np.nan

    factor_df = pd.DataFrame(factor, index=dates, columns=codes)
    ret_df = pd.DataFrame(rets, index=dates, columns=codes)
    factor_df.index.name = "date"
    ret_df.index.name = "date"
    return factor_df, ret_df


def save_wide_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out.to_csv(path, encoding="utf-8-sig")


def _window_mask(
    dates: pd.DatetimeIndex,
    k: int,
    delay: int,
    start_date,
    end_date,
    strict_window: bool,
) -> np.ndarray:
    mask = np.ones(len(dates), dtype=bool)
    if start_date is not None:
        mask &= dates >= pd.Timestamp(start_date).normalize()
    if end_date is not None:
        end = pd.Timestamp(end_date).normalize()
        mask &= dates <= end
        if strict_window:
            last_needed = delay + k
            for i, dt in enumerate(dates):
                if not mask[i]:
                    continue
                sell_loc = i + last_needed
                if sell_loc >= len(dates) or dates[sell_loc] > end:
                    mask[i] = False
    return mask


def run_analysis(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    kmax: int,
    output_dir: Path,
    min_obs: int,
    return_mode: str,
    show: bool,
    delay: int = 0,
    start_date=None,
    end_date=None,
    strict_window: bool = False,
    calendar: pd.DatetimeIndex | None = None,
) -> dict:
    if kmax < 1:
        raise ValueError("kmax 必须 >= 1")
    if delay < 0:
        raise ValueError("delay 必须 >= 0")

    factor, returns = align_panels(factor, returns, calendar=calendar)
    output_dir.mkdir(parents=True, exist_ok=True)

    ic_panel = {}
    rows = []
    for k in range(1, kmax + 1):
        fut = future_return_panel(returns, k, return_mode, delay=delay)
        ic = rank_ic_series(factor, fut, min_obs=min_obs)
        window = _window_mask(factor.index, k, delay, start_date, end_date, strict_window)
        ic = ic.where(pd.Series(window, index=factor.index))
        ic_panel[k] = ic
        valid = ic.dropna()
        rows.append(
            {
                "k": k,
                "mean_rankic": float(valid.mean()) if len(valid) else np.nan,
                "std_rankic": float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
                "rankicir": icir(ic),
                "n_days": int(valid.shape[0]),
                "avg_n_obs": float(ic.attrs["n_obs"].replace(0, np.nan).mean()),
            }
        )

    summary = pd.DataFrame(rows)
    ic_df = pd.DataFrame(ic_panel)
    ic_df.index.name = "date"
    ic_df.columns = [f"k={k}" for k in ic_df.columns]

    half_info = find_half_life(summary["k"].to_numpy(), summary["mean_rankic"].to_numpy())

    summary_path = output_dir / "rankic_summary.csv"
    series_path = output_dir / "rankic_series.csv"
    fig1_path = output_dir / "fig1_rankic_decay.png"
    fig2_path = output_dir / "fig2_rankicir_decay.png"
    meta_path = output_dir / "summary.json"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    ic_df.to_csv(series_path, encoding="utf-8-sig")

    setup_plot_style()
    plot_rankic_decay(summary, half_info, fig1_path)
    plot_rankicir_decay(summary, fig2_path)

    used_start = start_date if start_date is not None else factor.index.min()
    used_end = end_date if end_date is not None else factor.index.max()
    meta = {
        "kmax": kmax,
        "return_mode": return_mode,
        "delay": delay,
        "min_obs": min_obs,
        "strict_window": strict_window,
        "n_dates": int(factor.shape[0]),
        "n_stocks": int(factor.shape[1]),
        "date_start": str(pd.Timestamp(used_start).date()),
        "date_end": str(pd.Timestamp(used_end).date()),
        "calendar_start": str(factor.index.min().date()),
        "calendar_end": str(factor.index.max().date()),
        "half_life": half_info,
        "full_sample_rankicir": {
            str(int(row.k)): (None if pd.isna(row.rankicir) else float(row.rankicir))
            for row in summary.itertuples(index=False)
        },
        "files": {
            "summary": str(summary_path),
            "rankic_series": str(series_path),
            "fig1": str(fig1_path),
            "fig2": str(fig2_path),
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("======= 因子衰减结果 =======")
    print(f"样本区间: {meta['date_start']} ~ {meta['date_end']}")
    print(f"交易日数: {meta['n_dates']}  股票数: {meta['n_stocks']}  kmax: {kmax}")
    print(summary.to_string(index=False, float_format=lambda x: f"{x: .6f}"))
    if half_info["reached"]:
        print(f"RankIC半衰期: k = {half_info['k_half']:.2f}")
    else:
        print(half_info["note"])
    print(f"图一: {fig1_path}")
    print(f"图二: {fig2_path}")
    print(f"汇总表: {summary_path}")

    if show:
        setup_plot_style()
        img1 = plt.imread(fig1_path)
        img2 = plt.imread(fig2_path)
        fig, axes = plt.subplots(2, 1, figsize=(10, 10))
        axes[0].imshow(img1)
        axes[0].axis("off")
        axes[1].imshow(img2)
        axes[1].axis("off")
        fig.tight_layout()
        plt.show()

    return meta


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output)

    if args.demo:
        factor, returns = make_demo_data()
        sample_dir = Path("sample")
        sample_dir.mkdir(parents=True, exist_ok=True)
        save_wide_csv(factor, sample_dir / "factor.csv")
        save_wide_csv(returns, sample_dir / "returns.csv")
        long = (
            factor.stack(future_stack=True)
            .rename("factor")
            .to_frame()
            .join(returns.stack(future_stack=True).rename("ret"))
            .reset_index()
        )
        long.columns = ["date", "code", "factor", "ret"]
        long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y-%m-%d")
        long.to_csv(sample_dir / "data_long.csv", index=False, encoding="utf-8-sig")
        print(
            f"已生成示例数据: {sample_dir / 'factor.csv'} , "
            f"{sample_dir / 'returns.csv'} , {sample_dir / 'data_long.csv'}"
        )
    else:
        try:
            factor, returns = load_factor_and_returns(args)
        except Exception as exc:
            print(f"读取输入失败: {exc}", file=sys.stderr)
            return 1

    try:
        run_analysis(
            factor=factor,
            returns=returns,
            kmax=args.kmax,
            output_dir=output_dir,
            min_obs=args.min_obs,
            return_mode=args.return_mode,
            show=args.show,
            delay=args.delay,
            start_date=args.start_date,
            end_date=args.end_date,
            strict_window=args.strict_window,
        )
    except Exception as exc:
        print(f"计算失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
