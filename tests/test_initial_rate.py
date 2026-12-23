# tests/test_initial_rate.py
# Synthetic tests for initial-rate estimation and the L-H fit.
import numpy as np

from catlab.initial_rate import estimate_r0, fit_lh
from catlab.kinetics_engine import _lh_model

T = np.array([0, 15, 30, 45, 60, 90, 120], dtype=float)
K_TRUE = 4e-4
K_ADS_TRUE = 100.0
C0_VALUES = np.array([200, 400, 600, 1000], dtype=float) / 32.06 / 1000.0


def _synthetic_removal(c0):
    ct = _lh_model(T, K_TRUE, K_ADS_TRUE, c0)
    return 100.0 * (c0 - ct) / c0


def test_lh_fit_recovers_parameters_from_exact_rates():
    r0 = K_TRUE * K_ADS_TRUE * C0_VALUES / (1.0 + K_ADS_TRUE * C0_VALUES)
    fit = fit_lh(C0_VALUES, r0)
    assert fit["ok"]
    assert np.isclose(fit["k"], K_TRUE, rtol=1e-6)
    assert np.isclose(fit["K"], K_ADS_TRUE, rtol=1e-6)


def test_full_pipeline_recovers_initial_rates_and_lh_parameters():
    r0 = []
    n_used = []
    for c0 in C0_VALUES:
        res = estimate_r0(T, _synthetic_removal(c0), c0)
        assert res["ok"]
        r0.append(res["r0"])
        n_used.append(res["n_used"])
    assert n_used == [3, 3, 3, 3]
    assert np.allclose(
        r0,
        [1.5202e-4, 2.2487e-4, 2.6392e-4, 3.0479e-4],
        rtol=1e-3,
    )
    fit = fit_lh(C0_VALUES, np.array(r0))
    assert fit["ok"]
    assert np.isclose(fit["k"], 4.066e-4, rtol=2e-3)
    assert np.isclose(fit["K"], 97.6, rtol=2e-3)


def test_series_rejections():
    good_removal = _synthetic_removal(C0_VALUES[0])
    bad = good_removal.copy()
    bad[3] = 101.0
    res = estimate_r0(T, bad, C0_VALUES[0])
    assert not res["ok"] and res["reason"]

    t0_bad = good_removal.copy()
    t0_bad[0] = 5.0
    res = estimate_r0(T, t0_bad, C0_VALUES[0])
    assert not res["ok"] and res["reason"]

    res = estimate_r0(T[:3], good_removal[:3], C0_VALUES[0])
    assert not res["ok"] and res["reason"]


def test_two_distinct_c0_gives_no_fit():
    fit = fit_lh(C0_VALUES[:2], np.array([1.5e-4, 2.2e-4]))
    assert not fit["ok"]
    assert not fit["K_determined"]


def test_exact_first_order_data_has_undetermined_k():
    r0 = 0.02 * C0_VALUES
    fit = fit_lh(C0_VALUES, r0)
    assert not fit["K_determined"]
    assert np.isclose(fit["kK"], 0.02, rtol=1e-4)


def test_noisy_first_order_data_has_undetermined_k():
    r0 = 0.02 * C0_VALUES * np.array([1.03, 0.97, 0.98, 1.02])
    fit = fit_lh(C0_VALUES, r0)
    assert not fit["K_determined"]


def test_constant_rate_has_undetermined_k():
    r0 = np.full_like(C0_VALUES, 3e-4)
    fit = fit_lh(C0_VALUES, r0)
    assert not fit["K_determined"]


def test_replicate_times_give_same_r0():
    c0 = C0_VALUES[0]
    removal = _synthetic_removal(c0)
    t_unique = np.array([15.0, 30.0, 45.0])
    rem_unique = removal[[1, 2, 3]]
    t_rep = np.repeat(t_unique, 3)
    rem_rep = np.repeat(rem_unique, 3)
    res_unique = estimate_r0(t_unique, rem_unique, c0)
    res_rep = estimate_r0(t_rep, rem_rep, c0)
    assert res_unique["ok"] and res_rep["ok"]
    assert np.isclose(res_unique["r0"], res_rep["r0"], rtol=1e-9)


def test_two_distinct_times_are_rejected():
    c0 = C0_VALUES[0]
    removal = _synthetic_removal(c0)
    t_rep = np.array([15.0] * 3 + [30.0] * 3)
    rem_rep = np.repeat(removal[[1, 2]], 3)
    res = estimate_r0(t_rep, rem_rep, c0)
    assert not res["ok"] and res["reason"]


def test_random_linear_rates_keep_k_undetermined():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(3, 9)
        c = np.sort(rng.uniform(1e-3, 0.05, n))
        s = 10 ** rng.uniform(-4, -1)
        r0 = s * c
        fit = fit_lh(c, r0)
        assert not fit["K_determined"]


def test_k_at_the_zero_bound_does_not_divide_by_zero(monkeypatch):
    def fake_curve_fit(*args, **kwargs):
        return np.array([1.0, 1e-200]), np.eye(2) * 1e-6

    monkeypatch.setattr("catlab.initial_rate.curve_fit", fake_curve_fit)
    fit = fit_lh(C0_VALUES, 0.02 * C0_VALUES)
    assert fit["ok"]
    assert not fit["K_determined"]
    assert np.isnan(fit["k"])
    assert np.isfinite(fit["kK"])
