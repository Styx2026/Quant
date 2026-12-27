# -*- coding: utf-8 -*-
"""按目录加载各子程序，避免中文路径和同名模块互相覆盖。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(mod_name: str, relative_path: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def zscore_mod():
    return load_module("pipeline_factor_zscore", "zscore标准化/factor_zscore.py")


def decay_mod():
    return load_module("pipeline_factor_decay", "衰减/factor_decay.py")


def factor_test_mod():
    return load_module("pipeline_factor_test", "单因子检验/factor_test.py")


def incremental_mod():
    return load_module("pipeline_incremental", "相关性与增量信息检验/factor_incremental_test.py")


def backtest_mod():
    return load_module("pipeline_backtest", "回测/backtest.py")


def backtest_vwap_mod():
    return load_module("pipeline_backtest_vwap", "回测/backtest_vwap.py")


def optimizer_mod():
    folder = str(ROOT / "组合优化")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return load_module("pipeline_optimizer", "组合优化/portfolio_optimizer.py")


def cne5_mod():
    folder = str(ROOT / "组合优化")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return load_module("pipeline_cne5", "组合优化/cne5_descriptors.py")


def volatility_mod():
    folder = str(ROOT / "组合优化")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return load_module("pipeline_use4", "组合优化/use4_volatility.py")


def attribution_mod():
    return load_module("pipeline_attribution", "收益归因/收益归因.py")


def attribution_vwap_mod():
    return load_module("pipeline_attribution_vwap", "收益归因/收益归因_vwap.py")
