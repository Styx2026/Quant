# -*- coding: utf-8 -*-
"""风险估计用前一日暴露解释当日收益，并复用日度因子收益和特质收益。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "组合优化"))

from pipeline.align import align_market_data
from pipeline.config import PipelineConfig
from pipeline.cne5_styles import build_available_cne5_styles
from pipeline.risk import (
    DailyRiskReturns,
    _exposure_block_on,
    _fingerprint,
    _flag_mask,
    _regress_constrained_day,
    _sample_industry_names,
    _use4_risk_from_cache,
    estimate_cne5_risk,
    excess_return_panel,
    prepare_daily_risk_returns,
)
from pipeline.sample_data import make_sample_market_data
from use4_volatility import industry_exposure_from_names


def _time_varying_industry(data):
    calendar = data.calendar
    codes = data.codes
    base = pd.Series({c: data.industry.get(c) for c in codes})
    panel = pd.DataFrame([base.to_numpy()] * len(calendar), index=calendar, columns=codes)
    switched = codes[0]
    panel.loc[calendar[len(calendar) // 2] :, switched] = "机械" if base.loc[switched] != "机械" else "银行"
    data.industry = panel
    return switched


def _residual_on(data, styles, return_date, exposure_date):
    industry_names = _sample_industry_names(data)
    industry, style_mat, imputed, cap, _ = _exposure_block_on(
        data, exposure_date, data.codes, "cne5", styles, industry_names
    )
    calendar = data.calendar
    loc = int(calendar.get_loc(pd.Timestamp(return_date)))
    halt = _flag_mask(data.suspended, calendar, data.codes)
    st = _flag_mask(data.is_st, calendar, data.codes)
    resume_today = halt[loc - 1] & ~halt[loc] if loc > 0 else np.zeros(len(data.codes), dtype=bool)
    exclude = halt[loc] | resume_today
    leave = st[loc] | imputed
    y = excess_return_panel(data).loc[return_date].reindex(data.codes).to_numpy(dtype=float)
    beta, resid = _regress_constrained_day(y, cap, industry, style_mat, exclude, leave)
    names = ["country"] + [f"ind_{n}" for n in industry_names] + list(styles.used_styles or ["size"])
    return resid, names, beta, cap, industry


def test_daily_regression_uses_prior_day_exposure(tmp_path):
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=11))
    switched = _time_varying_industry(data)
    cache_dir = tmp_path / "risk_cache"
    config = PipelineConfig(risk_model="cne5", risk_lookback=40, min_obs=8, risk_cache_dir=str(cache_dir))
    cache = prepare_daily_risk_returns(data, config, model="cne5")

    first = data.calendar[0]
    early = data.calendar[20]
    prior = data.calendar[19]
    switch = data.calendar[len(data.calendar) // 2]
    switch_prior = data.calendar[len(data.calendar) // 2 - 1]
    late = data.calendar[-1]
    assert data.industry.loc[early, switched] != data.industry.loc[late, switched]
    assert data.industry.loc[switch_prior, switched] != data.industry.loc[switch, switched]
    assert cache.specific_returns.loc[first].isna().all()
    assert cache.factor_returns.loc[first].isna().all()

    styles = build_available_cne5_styles(data, min_obs=8, use_cache=False)
    resid_prior, names_prior, beta_prior, cap_prior, industry_prior = _residual_on(data, styles, early, prior)
    resid_same, _, _, _, _ = _residual_on(data, styles, early, early)
    cached = cache.specific_returns.loc[early].to_numpy(dtype=float)
    assert np.allclose(cached, resid_prior, equal_nan=True)
    assert not np.allclose(resid_prior, resid_same, equal_nan=True)
    assert set(names_prior).issubset(set(cache.factor_returns.columns))
    assert np.isfinite(cached).sum() > 10
    assert np.allclose(
        cache.factor_returns.loc[early, names_prior].to_numpy(dtype=float),
        beta_prior,
        equal_nan=True,
    )

    industry_cols = [i for i, name in enumerate(names_prior) if str(name).startswith("ind_")]
    styles_prior = build_available_cne5_styles(data, min_obs=8, use_cache=False)
    industry_block, style_block, imputed, cap_block, _ = _exposure_block_on(
        data, prior, data.codes, "cne5", styles_prior, _sample_industry_names(data)
    )
    y = excess_return_panel(data).loc[early].reindex(data.codes).to_numpy(dtype=float)
    in_regression = (
        np.all(np.isfinite(np.column_stack([industry_block, style_block])), axis=1)
        & np.isfinite(y)
        & np.isfinite(cap_block)
        & (cap_block > 0)
        & ~imputed
    )
    industry_weight = cap_block[in_regression] @ industry_block[in_regression]
    industry_weight = industry_weight / industry_weight.sum()
    assert abs(float(industry_weight @ beta_prior[industry_cols])) < 1e-8

    resid_switch_prior, _, _, _, _ = _residual_on(data, styles, switch, switch_prior)
    resid_switch_same, _, _, _, _ = _residual_on(data, styles, switch, switch)
    cached_switch = cache.specific_returns.loc[switch].to_numpy(dtype=float)
    assert np.allclose(cached_switch, resid_switch_prior, equal_nan=True)
    assert not np.allclose(resid_switch_prior, resid_switch_same, equal_nan=True)

    late_industry = data.industry.copy()
    frozen = data.industry.loc[late]
    late_industry.loc[prior] = frozen
    data_frozen = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=11))
    data_frozen.industry = late_industry
    resid_frozen, _, _, _, _ = _residual_on(data_frozen, styles, early, prior)
    assert not np.allclose(resid_prior, resid_frozen, equal_nan=True)

    first_risk = estimate_cne5_risk(data, late, config)
    second_risk = estimate_cne5_risk(data, data.calendar[-5], config)
    assert first_risk["factor_covariance"].shape[0] == len(first_risk["factor_names"])
    assert second_risk["specific_variance"].shape[0] == len(data.codes)
    assert (cache_dir / "cne5_factor_returns.parquet").exists()
    assert (cache_dir / "cne5_specific_returns.parquet").exists()

    again = prepare_daily_risk_returns(data, config, model="cne5")
    pd.testing.assert_frame_equal(cache.specific_returns, again.specific_returns)


def test_halt_and_st_leave_regression_but_keep_specific(tmp_path):
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=13))
    halt_code = data.codes[0]
    st_code = data.codes[1]
    day = data.calendar[25]
    data.suspended = pd.DataFrame(False, index=data.calendar, columns=data.codes)
    data.is_st = pd.DataFrame(False, index=data.calendar, columns=data.codes)
    data.suspended.loc[day, halt_code] = True
    data.is_st.loc[day, st_code] = True
    config = PipelineConfig(risk_model="cne5", min_obs=8, risk_cache_dir=str(tmp_path / "risk_cache"))
    cache = prepare_daily_risk_returns(data, config, model="cne5")
    assert np.isnan(cache.specific_returns.loc[day, halt_code])
    assert np.isfinite(cache.specific_returns.loc[day, st_code])
    assert np.isfinite(cache.factor_returns.loc[day]).all()


def test_resume_specific_freezes_pre_halt_exposure(tmp_path):
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=17))
    code = data.codes[0]
    halt_start = data.calendar[30]
    resume_day = data.calendar[33]
    pre_halt = data.calendar[29]
    data.suspended = pd.DataFrame(False, index=data.calendar, columns=data.codes)
    data.is_st = pd.DataFrame(False, index=data.calendar, columns=data.codes)
    data.suspended.loc[halt_start:data.calendar[32], code] = True
    data.returns.loc[halt_start:data.calendar[32], code] = np.nan
    data.close.loc[halt_start:data.calendar[32], code] = np.nan
    config = PipelineConfig(risk_model="cne5", min_obs=8, risk_cache_dir=str(tmp_path / "risk_cache"))
    cache = prepare_daily_risk_returns(data, config, model="cne5")

    assert cache.specific_returns.loc[halt_start:data.calendar[32], code].isna().all()
    assert np.isfinite(cache.specific_returns.loc[resume_day, code])

    styles = build_available_cne5_styles(data, min_obs=8, use_cache=False)
    industry_names = _sample_industry_names(data)
    industry, style_mat, _, _, _ = _exposure_block_on(
        data, pre_halt, data.codes, "cne5", styles, industry_names
    )
    loc = int(data.codes.get_loc(code))
    design = np.concatenate([[1.0], industry[loc], style_mat[loc]])
    factor_sum = cache.factor_returns.loc[halt_start:resume_day].sum().to_numpy(dtype=float)
    window = data.returns.loc[halt_start:resume_day, code].to_numpy(dtype=float)
    finite = np.isfinite(window)
    cumulative = float(np.prod(1.0 + window[finite]) - 1.0)
    expected = (cumulative - float(design @ factor_sum)) / np.sqrt(4.0)
    assert np.isclose(float(cache.specific_returns.loc[resume_day, code]), expected, atol=1e-6)

    changed = data.industry.copy()
    if isinstance(changed, pd.Series):
        changed = pd.DataFrame([changed.to_numpy()] * len(data.calendar), index=data.calendar, columns=data.codes)
    old_industry = changed.loc[pre_halt, code]
    changed.loc[resume_day, code] = "机械" if old_industry != "机械" else "银行"
    data.industry = changed
    industry_resume, style_resume, _, _, _ = _exposure_block_on(
        data, resume_day, data.codes, "cne5", styles, industry_names
    )
    design_resume = np.concatenate([[1.0], industry_resume[loc], style_resume[loc]])
    wrong = (cumulative - float(design_resume @ factor_sum)) / np.sqrt(4.0)
    assert not np.isclose(expected, wrong, atol=1e-6)


def test_risk_cache_fingerprint_ignores_volume_when_saved_styles_exist():
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=19))
    volume = data.volume.copy()
    shares = data.shares_outstanding.copy()
    styles = build_available_cne5_styles(data, min_obs=8, use_cache=False)
    data.volume = volume
    data.shares_outstanding = shares
    before_volume = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    data.volume = data.volume * 1.1
    after_volume = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    assert before_volume != after_volume

    data.cne5_styles = {name: panel.copy() for name, panel in styles.panels.items()}
    if getattr(styles, "imputed", None) is not None:
        data.cne5_styles["imputed"] = styles.imputed.copy()
    saved_first = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    data.volume = data.volume * 1.1
    data.shares_outstanding = data.shares_outstanding * 1.1
    saved_second = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    assert saved_first == saved_second


def test_risk_cache_fingerprint_tracks_style_panels():
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=19))
    styles = build_available_cne5_styles(data, min_obs=8, use_cache=False)
    first = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    changed = styles.panels["size"].copy()
    changed.iloc[-1, 0] = float(changed.iloc[-1, 0]) + 1.0
    styles.panels["size"] = changed
    second = _fingerprint(data, "cne5", list(styles.used_styles), styles=styles, min_obs=8)
    assert first != second


def test_partial_factor_returns_are_em_imputed_before_covariance():
    data = align_market_data(make_sample_market_data(n_days=90, n_stocks=36, seed=23))
    dates = data.calendar
    codes = data.codes
    rng = np.random.default_rng(23)
    factor_names = ["country", "ind_a", "size"]
    factor = pd.DataFrame(rng.normal(0.0, 0.01, size=(len(dates), 3)), index=dates, columns=factor_names)
    factor.iloc[0] = np.nan
    factor.iloc[10, 1] = np.nan
    specific = pd.DataFrame(rng.normal(0.0, 0.02, size=(len(dates), len(codes))), index=dates, columns=codes)
    cache = DailyRiskReturns("simple", "test", factor, specific)
    industry = np.zeros((len(codes), 1), dtype=float)
    industry[:, 0] = 1.0
    styles = rng.normal(0.0, 1.0, size=(len(codes), 1))
    cap = pd.to_numeric(data.market_cap.loc[dates[-1]].reindex(codes), errors="coerce").to_numpy(dtype=float)

    covariance, specific_variance = _use4_risk_from_cache(
        cache, data, dates, factor_names, dates[-1], industry, styles, cap
    )

    from use4_volatility import _em_impute_factor_returns, _validate_parameters

    filled = factor.to_numpy(dtype=float)
    filled = _em_impute_factor_returns(filled, _validate_parameters()["factor"]["corr_halflife"])
    assert np.isfinite(filled[10]).all()
    assert np.isnan(filled[0]).all()
    expected_cache = DailyRiskReturns("simple", "test", pd.DataFrame(filled, index=dates, columns=factor_names), specific)
    expected_cov, expected_spec = _use4_risk_from_cache(
        expected_cache, data, dates, factor_names, dates[-1], industry, styles, cap
    )
    assert np.allclose(covariance, expected_cov)
    assert np.allclose(specific_variance, expected_spec)
    raw_valid = np.all(np.isfinite(factor.to_numpy(dtype=float)), axis=1)
    assert int(raw_valid.sum()) == len(dates) - 2
    assert int(np.all(np.isfinite(filled), axis=1).sum()) == len(dates) - 1


def test_industry_exposure_from_names_changes_by_day():
    names = np.array(
        [
            ["银行", "医药"],
            ["机械", "医药"],
        ],
        dtype=object,
    )
    exposure, labels = industry_exposure_from_names(names)
    assert exposure.shape == (2, 2, 3)
    bank = labels.index("银行")
    machine = labels.index("机械")
    assert exposure[0, 0, bank] == 1.0
    assert exposure[1, 0, machine] == 1.0
    assert exposure[1, 0, bank] == 0.0
