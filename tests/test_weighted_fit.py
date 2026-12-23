# tests/test_weighted_fit.py
# Tests for optional SD-weighted nonlinear fitting and SD-column loading.
import io
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

st = pytest.importorskip("streamlit")
st.set_page_config = lambda *args, **kwargs: None

import app_ods  # noqa: E402

from catlab.kinetics_engine import (  # noqa: E402
    MODEL_NAMES,
    _best_model,
    _first_order,
    _fit_nonlinear,
)

C0 = 7.798e-3
T = np.array([15, 30, 45, 60, 90, 120], dtype=float)
NOISE = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.03], dtype=float)
CT = _first_order(T, 0.02, C0) * (1.0 + NOISE)


def _assert_same_fit(res_a, res_b, rtol=1e-6):
    best = _best_model(res_a, MODEL_NAMES)
    assert best == _best_model(res_b, MODEL_NAMES)
    ra = res_a[best]
    rb = res_b[best]
    assert np.allclose(ra["params"], rb["params"], rtol=rtol, atol=0.0)
    assert np.isclose(ra["aicc"], rb["aicc"], rtol=rtol, atol=0.0)
    for key in ra:
        if key.endswith("_se") and isinstance(ra[key], (int, float)):
            if np.isfinite(ra[key]):
                assert np.isclose(ra[key], rb[key], rtol=rtol, atol=0.0)


def test_constant_sigma_matches_unweighted_fit():
    unweighted = _fit_nonlinear(T, CT, C0)
    sigma = np.full_like(T, 0.01 * C0)
    weighted = _fit_nonlinear(T, CT, C0, sigma=sigma)
    _assert_same_fit(weighted, unweighted)


def test_scaling_all_sigma_changes_nothing():
    sigma = 0.01 * C0 * np.array([1.0, 2.0, 1.5, 3.0, 2.0, 1.0])
    res_1 = _fit_nonlinear(T, CT, C0, sigma=sigma)
    res_10 = _fit_nonlinear(T, CT, C0, sigma=10.0 * sigma)
    _assert_same_fit(res_10, res_1)


def test_large_sigma_outlier_downweights_bad_point():
    k_true = 0.02
    ct_out = _first_order(T, k_true, C0)
    ct_out[-1] *= 1.4
    sigma = np.full_like(T, 0.01 * C0)
    sigma[-1] = 1000.0 * C0
    unweighted = _fit_nonlinear(T, ct_out, C0)
    weighted = _fit_nonlinear(T, ct_out, C0, sigma=sigma)
    k_unweighted = unweighted["Pseudo-first"]["k"]
    k_weighted = weighted["Pseudo-first"]["k"]
    assert abs(k_weighted - k_true) < abs(k_unweighted - k_true)


def test_weighted_pseudo_first_matches_independent_calculation():
    sigma = 0.01 * C0 * np.array([1.0, 2.0, 1.5, 3.0, 2.0, 1.0])
    s = sigma / np.exp(np.mean(np.log(sigma)))

    def model(t, k):
        return C0 * np.exp(-k * t)

    popt, pcov = curve_fit(
        model,
        T,
        CT,
        p0=[0.01],
        sigma=s,
        absolute_sigma=False,
        bounds=([0.0], [np.inf]),
        maxfev=5000,
        gtol=1e-10,
    )
    se = np.sqrt(np.diag(pcov))[0]
    pred = model(T, *popt)
    n = len(T)
    rss = np.sum(((CT - pred) / s) ** 2)
    K = 2
    aic = n * np.log(rss / n) + 2 * K
    aicc = aic + 2 * K * (K + 1) / (n - K - 1)

    res = _fit_nonlinear(T, CT, C0, sigma=sigma)
    pfo = res["Pseudo-first"]
    assert np.isclose(pfo["params"][0], popt[0], rtol=1e-8, atol=0.0)
    assert np.isclose(pfo["k_se"], se, rtol=1e-8, atol=0.0)
    assert np.isclose(pfo["aicc"], aicc, rtol=1e-6, atol=1e-4)


def test_bad_sigma_raises_except_on_anchor():
    t_anchor = np.array([0, 15, 30, 45, 60, 90], dtype=float)
    ct_anchor = _first_order(t_anchor, 0.02, C0)
    ct_anchor[0] = C0
    base_sigma = np.full_like(t_anchor, 0.01 * C0)

    for bad in (0.0, -0.01 * C0, np.nan):
        sigma = base_sigma.copy()
        sigma[1] = bad
        with pytest.raises(ValueError):
            _fit_nonlinear(t_anchor, ct_anchor, C0, sigma=sigma)

    with pytest.raises(ValueError):
        _fit_nonlinear(t_anchor, ct_anchor, C0, sigma=base_sigma[:-1])

    for bad in (0.0, -0.01 * C0, np.nan):
        sigma = base_sigma.copy()
        sigma[0] = bad
        res = _fit_nonlinear(t_anchor, ct_anchor, C0, sigma=sigma)
        assert res["Pseudo-first"].get("converged", True)


class _Upload(io.BytesIO):
    name = "data.csv"


def test_loader_excludes_sd_columns_and_keeps_sd1_catalyst():
    data = (
        b"Time (min),CatA Removal (%),CatA Removal SD (%),SD-1 Removal (%)\n"
        b"0,0,0.5,0\n15,25,1.0,25\n30,44,1.0,44\n"
        b"45,58,1.0,58\n60,68,1.0,68\n90,81,1.0,81\n120,88,1.0,88\n"
    )
    df, time_col, removal_cols = app_ods._load_kinetic_data(_Upload(data))
    assert time_col == "Time (min)"
    assert removal_cols == ["CatA Removal (%)", "SD-1 Removal (%)"]
    assert "CatA Removal SD (%)" not in removal_cols
    assert app_ods.sd_column_for(df, "CatA Removal (%)") == "CatA Removal SD (%)"
    assert app_ods.sd_column_for(df, "SD-1 Removal (%)") is None

    fallback = (
        b"Time (min),CatA,CatA SD (%),SD-1\n"
        b"0,0,0.5,0\n15,25,1.0,25\n30,44,1.0,44\n"
        b"45,58,1.0,58\n60,68,1.0,68\n90,81,1.0,81\n120,88,1.0,88\n"
    )
    df2, _, removal_cols2 = app_ods._load_kinetic_data(_Upload(fallback))
    assert "CatA SD (%)" not in removal_cols2
    assert "CatA" in removal_cols2 and "SD-1" in removal_cols2
    assert app_ods.sd_column_for(df2, "CatA") == "CatA SD (%)"


@pytest.mark.parametrize(
    "sd_col",
    [
        "Cat-A Removal SD (%)",
        "Cat-A Removal SD(%)",
        "Cat-A Removal SD ( % )",
        "Cat-A Removal SD",
    ],
)
def test_sd_column_matching_variants(sd_col):
    frame = pd.DataFrame(
        {
            "Time (min)": [0, 15],
            "Cat-A Removal (%)": [0, 25],
            sd_col: [0.5, 1.0],
        }
    )
    assert app_ods.sd_column_for(frame, "Cat-A Removal (%)") == sd_col
    df, _, removal_cols = app_ods._load_kinetic_data(
        _Upload(frame.to_csv(index=False).encode("utf-8"))
    )
    assert removal_cols == ["Cat-A Removal (%)"]
    assert sd_col not in removal_cols


def test_tab1_weighted_fits_all_receive_sigma(monkeypatch):
    st_mock = MagicMock()
    st_mock.session_state = {}
    st_mock.columns.side_effect = lambda n, *a, **k: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    st_mock.button.side_effect = lambda label="", *a, **k: "Run" in str(label)
    st_mock.checkbox.side_effect = lambda label="", *a, **k: "Weight the fit" in str(label)
    st_mock.multiselect.return_value = []
    st_mock.slider.return_value = 0.85
    monkeypatch.setattr(app_ods, "st", st_mock)

    t = np.array([0, 15, 30, 45, 60, 75, 90, 120], dtype=float)
    rem = np.array([0, 25, 44, 58, 68, 76, 81, 88], dtype=float)
    sd = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=float)
    df = pd.DataFrame({"Time (min)": t, "CatA Removal (%)": rem, "CatA Removal SD (%)": sd})
    monkeypatch.setattr(
        app_ods,
        "_load_kinetic_data",
        lambda uploaded: (df, "Time (min)", ["CatA Removal (%)"]),
    )
    calls = []
    real_fit = app_ods._fit_nonlinear

    def spy(time, Ct, C0, sigma=None):
        calls.append(sigma)
        return real_fit(time, Ct, C0, sigma=sigma)

    monkeypatch.setattr(app_ods, "_fit_nonlinear", spy)
    cfg = {
        "C0": 500.0 / 32.06 / 1000.0,
        "c0_unit": "ppmS",
        "mw_poll": 184.26,
        "V_fuel": 0.01,
        "m_cat": 0.01,
        "fig_journal": None,
        "fig_width": "single",
    }
    app_ods._tab_kinetics(cfg, object())
    assert len(calls) >= 3
    assert all(sigma is not None for sigma in calls)
