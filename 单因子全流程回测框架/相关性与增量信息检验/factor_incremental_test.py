#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
相关性与增量信息检验

功能：
1. 在每个截面上计算新因子与每个组合已有因子的 RankIC（Spearman 秩相关），再对时间平均。
2. 在每个截面上把新因子对全部组合已有因子做多重线性回归，得到残差（增量信息）。
3. 输出表1（平均 RankIC）以及截面回归残差面板。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm


SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls", ".parquet", ".pq"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="新因子与已有因子的相关性检验（截面 RankIC）与增量信息检验（截面多重回归残差）"
    )
    parser.add_argument(
        "--data",
        type=str,
        help="合并后的因子面板文件，需包含日期、股票代码、新因子和组合已有因子列。支持 csv / xlsx / parquet。",
    )
    parser.add_argument(
        "--new-factor-file",
        type=str,
        help="新因子文件。与 --old-factor-file 一起使用，按日期和股票代码合并。",
    )
    parser.add_argument(
        "--old-factor-file",
        type=str,
        help="组合已有因子文件。与 --new-factor-file 一起使用，按日期和股票代码合并。",
    )
    parser.add_argument("--date-col", type=str, default="date", help="日期列名，默认 date")
    parser.add_argument("--code-col", type=str, default="code", help="股票代码列名，默认 code")
    parser.add_argument("--new-factor", type=str, help="新因子列名。单文件输入时必填。")
    parser.add_argument(
        "--old-factors",
        type=str,
        help="组合已有因子列名，多个因子用英文逗号分隔，例如 mom,value,size。省略时，除日期、代码、新因子外的数值列都视为组合已有因子。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="结果输出目录，默认 output",
    )
    parser.add_argument(
        "--min-obs",
        type=int,
        default=10,
        help="单个截面最少有效样本数，默认 10。样本不足的截面会被跳过。",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="回归前对每个截面上的新因子和组合已有因子做 z-score 标准化。",
    )
    parser.add_argument(
        "--rank-regress",
        action="store_true",
        help="回归前先把每个截面上的因子转为秩，再做多重线性回归。",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="生成示例数据并运行一遍完整检验。",
    )
    return parser.parse_args(argv)


def read_table(path: str | Path, code_col: str = "code") -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"暂不支持的文件格式: {suffix}，请使用 csv / xlsx / parquet")

    if suffix == ".csv":
        df = pd.read_csv(file_path, dtype={code_col: str})
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path, dtype={code_col: str})
    else:
        df = pd.read_parquet(file_path)

    if df.empty:
        raise ValueError(f"输入文件为空: {file_path}")
    if code_col in df.columns:
        df[code_col] = df[code_col].astype(str)
    return df


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def split_factor_names(text: str | None) -> list[str]:
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def infer_old_factors(
    df: pd.DataFrame,
    date_col: str,
    code_col: str,
    new_factor: str,
    specified: Iterable[str],
) -> list[str]:
    specified = list(specified)
    if specified:
        missing = [col for col in specified if col not in df.columns]
        if missing:
            raise KeyError(f"数据中缺少组合已有因子列: {missing}")
        return specified

    reserved = {date_col, code_col, new_factor}
    candidates = []
    for col in df.columns:
        if col in reserved:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            candidates.append(col)
    if not candidates:
        raise ValueError("未能自动识别组合已有因子列，请通过 --old-factors 显式指定。")
    return candidates


def to_finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def pairwise_valid_sample(
    group: pd.DataFrame,
    new_factor: str,
    old_factor: str,
) -> pd.DataFrame:
    pair = group[[new_factor, old_factor]].copy()
    pair[new_factor] = to_finite_numeric(pair[new_factor])
    pair[old_factor] = to_finite_numeric(pair[old_factor])
    return pair.dropna(subset=[new_factor, old_factor])


def complete_case_sample(
    group: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    used = group.copy()
    for col in columns:
        used[col] = to_finite_numeric(used[col])
    return used.dropna(subset=columns)


def prepare_panel(
    df: pd.DataFrame,
    date_col: str,
    code_col: str,
    new_factor: str,
    old_factors: list[str],
) -> pd.DataFrame:
    required = [date_col, code_col, new_factor, *old_factors]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"数据中缺少必要列: {missing}")

    panel = df[required].copy()
    panel[date_col] = pd.to_datetime(panel[date_col], errors="coerce")
    panel[code_col] = panel[code_col].astype(str)
    for col in [new_factor, *old_factors]:
        panel[col] = to_finite_numeric(panel[col])

    panel = panel.dropna(subset=[date_col, code_col])
    duplicated = panel.duplicated(subset=[date_col, code_col], keep=False)
    if duplicated.any():
        n_dup = int(duplicated.sum())
        raise ValueError(f"同一日期同一股票出现重复记录，共 {n_dup} 行，请先去重。")

    panel = panel.sort_values([date_col, code_col]).reset_index(drop=True)
    if panel.empty:
        raise ValueError("清洗后没有可用样本。")
    return panel


def load_input_panel(args: argparse.Namespace) -> tuple[pd.DataFrame, str, list[str]]:
    date_col = args.date_col
    code_col = args.code_col

    if args.data:
        panel = read_table(args.data, code_col=code_col)
        if not args.new_factor:
            raise ValueError("使用 --data 时必须指定 --new-factor。")
        new_factor = args.new_factor
        old_factors = infer_old_factors(
            panel, date_col, code_col, new_factor, split_factor_names(args.old_factors)
        )
        return prepare_panel(panel, date_col, code_col, new_factor, old_factors), new_factor, old_factors

    if args.new_factor_file and args.old_factor_file:
        new_df = read_table(args.new_factor_file, code_col=code_col)
        old_df = read_table(args.old_factor_file, code_col=code_col)
        for frame, name in ((new_df, "新因子文件"), (old_df, "组合已有因子文件")):
            for col in (date_col, code_col):
                if col not in frame.columns:
                    raise KeyError(f"{name}缺少列: {col}")

        if args.new_factor:
            new_factor = args.new_factor
        else:
            value_cols = [c for c in new_df.columns if c not in {date_col, code_col}]
            if len(value_cols) != 1:
                raise ValueError("新因子文件除日期和代码外应只有一列因子值，或通过 --new-factor 指定列名。")
            new_factor = value_cols[0]

        old_factors = infer_old_factors(
            old_df, date_col, code_col, new_factor="", specified=split_factor_names(args.old_factors)
        )
        merged = new_df[[date_col, code_col, new_factor]].merge(
            old_df[[date_col, code_col, *old_factors]],
            on=[date_col, code_col],
            how="outer",
        )
        if merged.empty:
            raise ValueError("新因子与组合已有因子按日期和股票代码合并后没有样本。")
        return prepare_panel(merged, date_col, code_col, new_factor, old_factors), new_factor, old_factors

    raise ValueError("请提供 --data，或同时提供 --new-factor-file 与 --old-factor-file。也可使用 --demo。")


def cross_section_rank_ic(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        return np.nan
    return float(x[valid].corr(y[valid], method="spearman"))


def compute_rank_ic_tables(
    panel: pd.DataFrame,
    date_col: str,
    new_factor: str,
    old_factors: list[str],
    min_obs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_rows: list[dict] = []

    for date, group in panel.groupby(date_col, sort=True):
        row: dict = {date_col: date}
        for old_factor in old_factors:
            pair = pairwise_valid_sample(group, new_factor, old_factor)
            row[f"n_obs_{old_factor}"] = int(len(pair))
            if len(pair) < min_obs:
                row[old_factor] = np.nan
            else:
                row[old_factor] = cross_section_rank_ic(pair[new_factor], pair[old_factor])
        daily_rows.append(row)

    daily = pd.DataFrame(daily_rows)
    summary_rows = []
    for old_factor in old_factors:
        series = daily[old_factor].dropna()
        n_obs_series = daily.loc[daily[old_factor].notna(), f"n_obs_{old_factor}"]
        mean_rank_ic = float(series.mean()) if not series.empty else np.nan
        std_rank_ic = float(series.std(ddof=1)) if len(series) > 1 else np.nan
        summary_rows.append(
            {
                "new_factor": new_factor,
                "old_factor": old_factor,
                "mean_rank_ic": mean_rank_ic,
                "abs_mean_rank_ic": abs(mean_rank_ic) if pd.notna(mean_rank_ic) else np.nan,
                "rank_ic_std": std_rank_ic,
                "rank_ic_ir": (mean_rank_ic / std_rank_ic) if std_rank_ic and std_rank_ic > 0 else np.nan,
                "positive_ratio": float((series > 0).mean()) if not series.empty else np.nan,
                "mean_n_obs": float(n_obs_series.mean()) if not n_obs_series.empty else np.nan,
                "n_dates": int(series.shape[0]),
            }
        )

    summary = pd.DataFrame(summary_rows)
    return summary, daily


def _transform_cross_section(
    group: pd.DataFrame,
    columns: list[str],
    standardize: bool,
    rank_regress: bool,
) -> pd.DataFrame:
    transformed = group[columns].copy()
    if rank_regress:
        transformed = transformed.rank(method="average", na_option="keep")
    if standardize:
        std = transformed.std(ddof=0).replace(0, np.nan)
        transformed = (transformed - transformed.mean()) / std
    return transformed


def compute_cross_section_residuals(
    panel: pd.DataFrame,
    date_col: str,
    code_col: str,
    new_factor: str,
    old_factors: list[str],
    min_obs: int,
    standardize: bool,
    rank_regress: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    residual_frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    min_needed = max(min_obs, len(old_factors) + 2)

    for date, group in panel.groupby(date_col, sort=True):
        used = complete_case_sample(
            group[[date_col, code_col, new_factor, *old_factors]],
            [new_factor, *old_factors],
        )
        n_obs = int(len(used))
        row = {
            date_col: date,
            "n_obs": n_obs,
            "r_squared": np.nan,
            "adj_r_squared": np.nan,
            "residual_std": np.nan,
            "skipped": True,
        }
        for old_factor in old_factors:
            row[f"beta_{old_factor}"] = np.nan
        row["intercept"] = np.nan

        if n_obs < min_needed:
            summary_rows.append(row)
            continue

        transformed = _transform_cross_section(
            used, [new_factor, *old_factors], standardize=standardize, rank_regress=rank_regress
        )
        valid = transformed[[new_factor, *old_factors]].notna().all(axis=1)
        transformed = transformed.loc[valid]
        used = used.loc[valid]
        y = transformed[new_factor]
        x = sm.add_constant(transformed[old_factors], has_constant="add")

        if len(used) < min_needed or x.shape[1] >= len(used):
            summary_rows.append(row)
            continue

        try:
            model = sm.OLS(y, x, missing="drop").fit()
        except Exception:
            summary_rows.append(row)
            continue

        fitted = model.fittedvalues
        resid = model.resid
        out = pd.DataFrame(
            {
                date_col: used[date_col].to_numpy(),
                code_col: used[code_col].to_numpy(),
                new_factor: used[new_factor].to_numpy(),
                "fitted": fitted.to_numpy(),
                "residual": resid.to_numpy(),
            }
        )
        residual_frames.append(out)

        row["skipped"] = False
        row["n_obs"] = int(len(used))
        row["r_squared"] = float(model.rsquared)
        row["adj_r_squared"] = float(model.rsquared_adj)
        row["residual_std"] = float(resid.std(ddof=1)) if len(resid) > 1 else np.nan
        row["intercept"] = float(model.params.get("const", np.nan))
        for old_factor in old_factors:
            row[f"beta_{old_factor}"] = float(model.params.get(old_factor, np.nan))
        summary_rows.append(row)

    residuals = (
        pd.concat(residual_frames, ignore_index=True)
        if residual_frames
        else pd.DataFrame(columns=[date_col, code_col, new_factor, "fitted", "residual"])
    )
    regression_summary = pd.DataFrame(summary_rows)
    return residuals, regression_summary


def generate_demo_data(path: Path, n_dates: int = 60, n_stocks: int = 200, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{i:06d}" for i in range(1, n_stocks + 1)]

    rows = []
    for date in dates:
        mom = rng.normal(0, 1, n_stocks)
        value = rng.normal(0, 1, n_stocks)
        size = rng.normal(0, 1, n_stocks)
        unique = rng.normal(0, 1, n_stocks)
        # 新因子与动量相关较高，与估值轻度相关，并保留一部分独立信息
        new_factor = 0.55 * mom + 0.20 * value + 0.05 * size + 0.70 * unique
        # 各因子独立缺失，模拟同一截面上并非每只股票都具备全部因子
        new_factor = new_factor.astype(float)
        mom = mom.astype(float)
        value = value.astype(float)
        size = size.astype(float)
        new_factor[rng.random(n_stocks) < 0.04] = np.nan
        mom[rng.random(n_stocks) < 0.06] = np.nan
        value[rng.random(n_stocks) < 0.05] = np.nan
        size[rng.random(n_stocks) < 0.03] = np.nan
        for i, code in enumerate(codes):
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "code": code,
                    "new_alpha": new_factor[i],
                    "mom": mom[i],
                    "value": value[i],
                    "size": size[i],
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def print_table1(summary: pd.DataFrame) -> None:
    display = summary.copy()
    numeric_cols = [
        "mean_rank_ic",
        "abs_mean_rank_ic",
        "rank_ic_std",
        "rank_ic_ir",
        "positive_ratio",
    ]
    for col in numeric_cols:
        display[col] = display[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    print("\n表1  新因子与组合已有因子的平均 RankIC")
    print(display.to_string(index=False))


def run(args: argparse.Namespace) -> dict[str, Path]:
    if args.demo:
        demo_path = Path("data") / "sample_factors.csv"
        generate_demo_data(demo_path)
        demo = pd.read_csv(demo_path)
        demo[["date", "code", "new_alpha"]].to_csv(
            Path("data") / "sample_new_factor.csv", index=False, encoding="utf-8-sig"
        )
        demo[["date", "code", "mom", "value", "size"]].to_csv(
            Path("data") / "sample_old_factors.csv", index=False, encoding="utf-8-sig"
        )
        args.data = str(demo_path)
        args.new_factor = args.new_factor or "new_alpha"
        args.old_factors = args.old_factors or "mom,value,size"
        print(f"已生成示例数据: {demo_path}")

    panel, new_factor, old_factors = load_input_panel(args)
    date_col = args.date_col
    code_col = args.code_col
    output_dir = Path(args.output_dir)

    rank_ic_summary, rank_ic_daily = compute_rank_ic_tables(
        panel, date_col, new_factor, old_factors, args.min_obs
    )
    residuals, regression_summary = compute_cross_section_residuals(
        panel=panel,
        date_col=date_col,
        code_col=code_col,
        new_factor=new_factor,
        old_factors=old_factors,
        min_obs=args.min_obs,
        standardize=args.standardize,
        rank_regress=args.rank_regress,
    )

    outputs = {
        "table1": output_dir / "表1_新因子与组合已有因子RankIC.csv",
        "rank_ic_daily": output_dir / "截面RankIC明细.csv",
        "residuals": output_dir / "多重线性回归残差.csv",
        "regression_summary": output_dir / "截面回归摘要.csv",
    }
    write_csv(rank_ic_summary, outputs["table1"])
    write_csv(rank_ic_daily, outputs["rank_ic_daily"])
    write_csv(residuals, outputs["residuals"])
    write_csv(regression_summary, outputs["regression_summary"])

    n_dates = panel[date_col].nunique()
    n_stocks = panel[code_col].nunique()
    n_reg_ok = int((~regression_summary["skipped"]).sum()) if not regression_summary.empty else 0
    mean_r2 = (
        float(regression_summary.loc[~regression_summary["skipped"], "r_squared"].mean())
        if n_reg_ok
        else np.nan
    )

    print("=" * 64)
    print("相关性与增量信息检验")
    print("=" * 64)
    print(f"新因子: {new_factor}")
    print(f"组合已有因子: {', '.join(old_factors)}")
    print(f"样本: {n_dates} 个截面, {n_stocks} 只股票, {len(panel)} 条记录")
    print_table1(rank_ic_summary)
    print("\n增量信息（截面多重线性回归）")
    print(f"有效回归截面数: {n_reg_ok} / {len(regression_summary)}")
    if pd.notna(mean_r2):
        print(f"平均 R^2: {mean_r2:.4f}")
        print(f"平均残差占比（1 - R^2）: {1 - mean_r2:.4f}")
    print(f"残差记录数: {len(residuals)}")
    print("\n输出文件:")
    for path in outputs.values():
        print(f"  {path}")
    return outputs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
