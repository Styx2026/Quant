"""截面因子 z-score 标准化命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from factor_zscore import standardize_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对截面因子做中位数去极值、可选缺失填充、行业市值中性化和 z-score 标准化。"
    )
    parser.add_argument("-i", "--input", required=True, help="输入文件路径，支持 csv / xlsx / xls")
    parser.add_argument("-o", "--output", required=True, help="输出文件路径，支持 csv / xlsx")
    parser.add_argument("--date-col", default="日期", help="截面日期列名，默认: 日期")
    parser.add_argument("--stock-col", default="股票代码", help="个股代码列名，默认: 股票代码")
    parser.add_argument("--industry-col", default="行业", help="行业列名，默认: 行业")
    parser.add_argument("--mktcap-col", default="市值", help="市值列名，默认: 市值")
    parser.add_argument(
        "--factor-cols",
        nargs="+",
        default=None,
        help="因子列名，可指定多个。省略时自动使用除日期、股票代码、行业、市值以外的数值列。",
    )
    parser.add_argument(
        "--fill-missing",
        dest="fill_missing",
        action="store_true",
        default=True,
        help="开启缺失值处理：用同行业均值填充（默认开启）",
    )
    parser.add_argument(
        "--no-fill-missing",
        dest="fill_missing",
        action="store_false",
        help="关闭缺失值处理，缺失因子在后续步骤中保持缺失",
    )
    parser.add_argument("--n-mad", type=float, default=5.0, help="中位数去极值倍数，默认 5")
    parser.add_argument(
        "--ddof",
        type=int,
        default=1,
        choices=[0, 1],
        help="标准化时标准差的自由度，默认 1",
    )
    parser.add_argument(
        "--drop-raw",
        action="store_true",
        help="输出中不保留原始因子列，只保留标准化结果",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="CSV 读写编码，默认 utf-8-sig",
    )
    return parser.parse_args()


def read_table(path: Path, encoding: str, stock_col: str | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    dtype = {stock_col: str} if stock_col else None
    if suffix == ".csv":
        df = pd.read_csv(path, encoding=encoding, dtype=dtype)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype=dtype)
    else:
        raise ValueError(f"不支持的输入格式: {suffix}，请使用 csv / xlsx / xls")

    if stock_col and stock_col in df.columns:
        df[stock_col] = df[stock_col].astype(str)
    return df


def write_table(df: pd.DataFrame, path: Path, encoding: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False, encoding=encoding)
        return
    if suffix in {".xlsx", ".xls"}:
        df.to_excel(path, index=False)
        return
    raise ValueError(f"不支持的输出格式: {suffix}，请使用 csv / xlsx")


def infer_factor_cols(
    df: pd.DataFrame,
    date_col: str,
    stock_col: str,
    industry_col: str,
    mktcap_col: str,
) -> list[str]:
    reserved = {date_col, stock_col, industry_col, mktcap_col}
    factor_cols = [
        col
        for col in df.columns
        if col not in reserved and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not factor_cols:
        raise ValueError("未能自动识别因子列，请通过 --factor-cols 显式指定。")
    return factor_cols


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    df = read_table(input_path, encoding=args.encoding, stock_col=args.stock_col)
    factor_cols = args.factor_cols or infer_factor_cols(
        df,
        date_col=args.date_col,
        stock_col=args.stock_col,
        industry_col=args.industry_col,
        mktcap_col=args.mktcap_col,
    )

    stock_col = args.stock_col if args.stock_col in df.columns else None
    result = standardize_panel(
        df,
        date_col=args.date_col,
        factor_cols=factor_cols,
        industry_col=args.industry_col,
        mktcap_col=args.mktcap_col,
        stock_col=stock_col,
        fill_missing=args.fill_missing,
        n_mad=args.n_mad,
        ddof=args.ddof,
        keep_raw=not args.drop_raw,
    )
    write_table(result, output_path, encoding=args.encoding)
    print(f"已处理 {df[args.date_col].nunique()} 个截面、{len(factor_cols)} 个因子，结果写入: {output_path}")
    print(f"缺失值处理: {'开启' if args.fill_missing else '关闭'}")
    print(f"因子列: {', '.join(factor_cols)}")


if __name__ == "__main__":
    main()
