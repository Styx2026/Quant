# -*- coding: utf-8 -*-
"""全流程命令行入口。"""

from __future__ import annotations

import argparse

from pipeline import FactorPipeline, PipelineConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="单因子全流程：构造、衰减与期限扫描、检验、增量、组合回测、归因")
    p.add_argument("--demo", action="store_true", help="使用内置示例数据")
    p.add_argument("--data-dir", type=str, default=None, help="统一数据目录，见 README")
    p.add_argument("--config", type=str, default=None, help="JSON 配置文件")
    p.add_argument("--delay", type=int, default=None, help="换仓延迟（交易日）")
    p.add_argument("--horizon", type=int, default=None, help="持仓期；省略则先算半衰期，再取整作为持仓天数")
    p.add_argument("--decay-start", type=str, default=None)
    p.add_argument("--decay-end", type=str, default=None)
    p.add_argument("--backtest-start", type=str, default=None)
    p.add_argument("--backtest-end", type=str, default=None)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--risk-model", type=str, default=None, choices=["simple", "cne5", "provided"])
    p.add_argument("--incremental-baseline", type=str, default=None, choices=["auto", "existing", "cne5"])
    p.add_argument("--attribution-model", type=str, default=None, choices=["cne5", "simple"])
    p.add_argument("--rebalance-mode", type=str, default=None, choices=["close", "vwap"], help="close=尾盘调仓，vwap=VWAP调仓")
    p.add_argument("--vwap-participation", type=float, default=None, help="VWAP 调仓的当日参与率上限")
    return p.parse_args()


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    config = PipelineConfig.from_json(args.config) if args.config else PipelineConfig()
    updates = {
        "delay": args.delay,
        "horizon_days": args.horizon,
        "decay_start": args.decay_start,
        "decay_end": args.decay_end,
        "backtest_start": args.backtest_start,
        "backtest_end": args.backtest_end,
        "output_dir": args.output,
        "risk_model": args.risk_model,
        "incremental_baseline": args.incremental_baseline,
        "attribution_model": args.attribution_model,
        "rebalance_mode": args.rebalance_mode,
        "vwap_participation": args.vwap_participation,
    }
    payload = config.to_dict()
    for key, value in updates.items():
        if value is not None:
            payload[key] = value
    if args.demo and not payload.get("existing_factor_names"):
        payload["existing_factor_names"] = ["value", "size", "mom"]
        payload["fill_missing"] = False
    return PipelineConfig.from_mapping(payload)


def main() -> None:
    args = parse_args()
    config = _config_from_args(args)
    if args.demo:
        pipe = FactorPipeline.demo(config)
    elif args.data_dir:
        pipe = FactorPipeline.from_dir(args.data_dir, config)
    else:
        raise SystemExit("请使用 --demo，或通过 --data-dir 提供统一数据目录。")
    result = pipe.run()
    result.print_summary()


if __name__ == "__main__":
    main()
