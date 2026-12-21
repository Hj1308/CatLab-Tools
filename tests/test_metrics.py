# tests/test_metrics.py
# Unit tests for catlab/metrics.py — pure scientific helpers.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from scipy import stats as scipy_stats

from catlab.metrics import (
    R_GAS,
    _C0_both,
    _initial_tof_site,
    _initial_tof_mass,
    _arrhenius_ci,
    arrhenius_fit,
    c_to_user,
    linear_intercept_check,
)

MW_S = 32.06


# ---- _C0_both ---------------------------------------------------------
def test_C0_both_ppmS_volumetric():
    # 250 ppmS = 250 mg(S)/L -> 250/32.06/1000 mol/L compound (n_sulfur=1)
    c0_compound, c0_s = _C0_both(250.0, "ppmS", None, None, n_sulfur=1)
    expected = 250.0 / MW_S / 1000.0
    assert np.isclose(c0_compound, expected)
    assert np.isclose(c0_s, expected)


def test_C0_both_ppmS_mass_basis_uses_density():
    # mass basis: mg/kg fuel, so mg/L = value * rho (g/mL == kg/L)
    c0_compound, c0_s = _C0_both(250.0, "ppmS", None, 0.8, n_sulfur=1, ppms_volumetric=False)
    expected = 250.0 * 0.8 / MW_S / 1000.0
    assert np.isclose(c0_compound, expected)
    assert np.isclose(c0_s, expected)


def test_C0_both_non_ppmS_splits_by_n_sulfur():
    # DBT has 1 sulfur atom; a compound with n_sulfur=2 gives C0_S = 2*C0_compound
    c0_compound, c0_s = _C0_both(0.01, "mol/L", None, None, n_sulfur=2)
    assert np.isclose(c0_compound, 0.01)
    assert np.isclose(c0_s, 0.02)


# ---- _initial_tof_site / _initial_tof_mass -----------------------------
def test_initial_tof_site_arithmetic():
    # r0 * V / n_sites = 1.949470e-4 * 0.010 / 2.5e-5 = 0.0779788 min^-1
    val = _initial_tof_site(1.949470e-4, 0.010, 2.5e-5)
    assert np.isclose(val, 0.0779788, rtol=1e-9)


def test_initial_tof_mass_arithmetic():
    # r0 * V * 1000 / m = 1.949470e-4 * 0.010 * 1000 / 0.05 = 0.0389894 mmol/g/min
    val = _initial_tof_mass(1.949470e-4, 0.010, 0.05)
    assert np.isclose(val, 0.0389894, rtol=1e-9)


def test_initial_tof_nan_for_none_or_nonpositive():
    assert np.isnan(_initial_tof_site(None, 0.010, 2.5e-5))
    assert np.isnan(_initial_tof_site(1e-4, 0.010, 0.0))
    assert np.isnan(_initial_tof_site(1e-4, 0.010, -1.0))
    assert np.isnan(_initial_tof_mass(None, 0.010, 0.05))
    assert np.isnan(_initial_tof_mass(1e-4, 0.010, 0.0))
    assert np.isnan(_initial_tof_mass(1e-4, 0.010, -1.0))


# ---- _arrhenius_ci -----------------------------------------------------
def test_arrhenius_ci_three_points():
    # cov is a placeholder; only the SEs and n_T matter for the ratio.
    cov = np.array([[0.5, 0.1], [0.1, 0.2]])
    Ea_ci, lnA_ci, df = _arrhenius_ci(cov, 3)
    assert df == 1
    t_crit = scipy_stats.t.ppf(0.975, 1)
    assert np.isclose(Ea_ci, np.sqrt(0.5) * 8.314 / 1000.0 * t_crit)
    assert np.isclose(lnA_ci, np.sqrt(0.2) * t_crit)


def test_arrhenius_ci_five_points():
    cov = np.array([[0.5, 0.1], [0.1, 0.2]])
    Ea_ci, lnA_ci, df = _arrhenius_ci(cov, 5)
    assert df == 3
    t_crit = scipy_stats.t.ppf(0.975, 3)
    assert np.isclose(Ea_ci, np.sqrt(0.5) * 8.314 / 1000.0 * t_crit)
    assert np.isclose(lnA_ci, np.sqrt(0.2) * t_crit)


def test_arrhenius_ci_two_points_nan():
    Ea_ci, lnA_ci, df = _arrhenius_ci(np.zeros((2, 2)), 2)
    assert df == 0
    assert np.isnan(Ea_ci)
    assert np.isnan(lnA_ci)


# ---- arrhenius_fit -----------------------------------------------------
def test_arrhenius_fit_noise_free_unweighted():
    T_K = np.array([25.0, 35.0, 45.0, 55.0]) + 273.15
    A = 1e6
    k = A * np.exp(-50_000.0 / (R_GAS * T_K))
    fit = arrhenius_fit(T_K, k)
    assert fit["weighted"] is False
    assert np.isclose(fit["Ea_kJ"], 50.0, atol=1e-6)
    assert np.isclose(fit["lnA"], np.log(A), atol=1e-6)


def test_arrhenius_fit_equal_relative_se_matches_unweighted():
    T_K = np.array([25.0, 35.0, 45.0, 55.0]) + 273.15
    k = 1e6 * np.exp(-50_000.0 / (R_GAS * T_K))
    k_se = 0.02 * k
    unweighted = arrhenius_fit(T_K, k)
    weighted = arrhenius_fit(T_K, k, k_se=k_se)
    assert weighted["weighted"] is True
    assert np.isclose(weighted["Ea_kJ"], unweighted["Ea_kJ"], atol=1e-9)


def test_arrhenius_fit_downweights_large_se_outlier():
    T_K = np.array([25.0, 35.0, 45.0, 55.0, 65.0]) + 273.15
    k = 1e6 * np.exp(-50_000.0 / (R_GAS * T_K))
    k_obs = k.copy()
    k_obs[-1] *= 1.30
    k_se = 0.02 * k
    k_se[-1] = 0.50 * k_obs[-1]
    unweighted = arrhenius_fit(T_K, k_obs)
    weighted = arrhenius_fit(T_K, k_obs, k_se=k_se)
    assert weighted["weighted"] is True
    assert abs(weighted["Ea_kJ"] - 50.0) < abs(unweighted["Ea_kJ"] - 50.0)


def test_arrhenius_fit_two_temperatures_no_ci():
    T_K = np.array([25.0, 60.0]) + 273.15
    k = 1e6 * np.exp(-50_000.0 / (R_GAS * T_K))
    fit = arrhenius_fit(T_K, k)
    assert fit["df"] == 0
    assert np.isnan(fit["Ea_ci"])
    assert np.isnan(fit["lnA_ci"])
    assert np.isfinite(fit["Ea_kJ"])


def test_arrhenius_fit_rejects_too_few_or_nonpositive():
    with pytest.raises(ValueError):
        arrhenius_fit(np.array([298.15]), np.array([0.01]))
    T_two = np.array([298.15, 308.15])
    with pytest.raises(ValueError):
        arrhenius_fit(T_two, np.array([0.01, 0.0]))
    with pytest.raises(ValueError):
        arrhenius_fit(T_two, np.array([0.01, -0.002]))


# ---- c_to_user ---------------------------------------------------------
def test_c_to_user_ppmS():
    # mol/L -> mg(S)/L = *32.06*1000
    assert np.isclose(c_to_user(0.0077978789769, "ppmS", None), 250.0, rtol=1e-9)


def test_c_to_user_ppm_and_mgL():
    assert np.isclose(c_to_user(0.001, "ppm", 184.26), 184.26)
    assert np.isclose(c_to_user(0.001, "mg/L", 184.26), 184.26)


def test_c_to_user_mmol_and_gL():
    assert np.isclose(c_to_user(0.001, "mmol/L", None), 1.0)
    assert np.isclose(c_to_user(0.001, "g/L", 184.26), 0.18426)


def test_c_to_user_molL_passthrough():
    assert c_to_user(0.001, "mol/L", None) == 0.001


# ---- linear_intercept_check ---------------------------------------------
def test_intercept_check_exact_line_no_deviation():
    x = np.array([10.0, 20.0, 40.0, 80.0])
    y = 2.0 * x + 5.0  # exact line, intercept 5 == expected
    chk = linear_intercept_check(x, y, expected=5.0)
    assert chk["deviates"] is False
    assert np.isclose(chk["intercept"], 5.0)


def test_intercept_check_offset_intercept_deviates():
    rng = np.random.default_rng(0)
    x = np.linspace(1.0, 10.0, 20)
    y = 2.0 * x + 0.30 + rng.normal(0, 1e-3, x.size)
    chk = linear_intercept_check(x, y, expected=0.0)
    assert chk["deviates"] is True
    assert chk["intercept"] > 0.0


def test_intercept_check_two_points_no_deviation():
    x = np.array([1.0, 2.0])
    y = np.array([0.3, 0.5])  # any values; n < 3 must give deviates False
    chk = linear_intercept_check(x, y, expected=0.0)
    assert chk["deviates"] is False
    assert np.isnan(chk["intercept"])


def test_intercept_check_real_first_order_not_deviating():
    # Synthetic first-order removal (no fast initial step): the ln(C0/C) line
    # passes through the origin, so the PFO intercept must not deviate.
    t = np.array([20.0, 40.0, 80.0, 180.0, 240.0])
    C0 = 7.798e-3
    k = 0.008
    Ct = C0 * np.exp(-k * t)
    y = np.log(C0 / Ct)
    chk = linear_intercept_check(t, y, expected=0.0)
    assert chk["deviates"] is False


def test_intercept_check_initial_drop_deviates():
    # Synthetic data with a fast initial step (~24 % removed instantly) followed
    # by first-order decay: the ln(C0/C) line does not pass through the origin.
    t = np.array([20.0, 40.0, 80.0, 180.0, 240.0])
    C0 = 7.798e-3
    A = 0.76
    k = 0.006
    Ct = A * C0 * np.exp(-k * t)
    y = np.log(C0 / Ct)
    chk = linear_intercept_check(t, y, expected=0.0)
    assert chk["deviates"] is True
    assert chk["intercept"] > 0.0


def test_intercept_check_reports_r2():
    from catlab.metrics import linear_intercept_check

    x = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    straight = linear_intercept_check(x, 0.01 * x, 0.0)
    curved = linear_intercept_check(x, np.sqrt(x), 0.0)
    assert straight["r2"] > 0.999
    assert curved["r2"] < straight["r2"]
    assert np.isnan(linear_intercept_check(x[:2], x[:2], 0.0)["r2"])
