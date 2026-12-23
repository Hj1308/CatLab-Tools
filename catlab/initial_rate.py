# catlab/initial_rate.py
# Initial-rate estimation from a single concentration-time series and
# Langmuir-Hinshelwood fitting of initial rate vs initial concentration.
# Pure numpy/scipy helpers: no Streamlit import and SI units (mol/L, min).
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as _t_dist


def estimate_r0(t, removal_pct, C0):
    """Estimate the initial rate r0 from one concentration-time series.

    Parameters
    ----------
    t : array-like
        Times in minutes.
    removal_pct : array-like
        Removal percentages (0-100).
    C0 : float
        Initial concentration in mol/L.

    Returns
    -------
    dict
        Keys: ``ok``, ``r0`` (mol/L/min), ``se``, ``n_used``, ``flag`` and
        ``reason`` (None when accepted).  Rejected series have ``ok=False``
        and a non-empty ``reason``.
    """
    t = np.asarray(t, dtype=float)
    rem = np.asarray(removal_pct, dtype=float)
    result = {
        "ok": False,
        "r0": float("nan"),
        "se": float("nan"),
        "n_used": 0,
        "flag": False,
        "reason": None,
    }
    if t.shape != rem.shape:
        result["reason"] = "time and removal arrays have different lengths"
        return result
    if not np.isfinite(C0) or C0 <= 0.0:
        result["reason"] = "C0 must be finite and > 0"
        return result
    valid_pair = np.isfinite(t) & np.isfinite(rem)
    t = t[valid_pair]
    rem = rem[valid_pair]
    out_of_range = ((rem < 0.0) & ~np.isclose(rem, 0.0)) | ((rem > 100.0) & ~np.isclose(rem, 100.0))
    if np.any(out_of_range):
        result["reason"] = "removal outside 0-100 %"
        return result
    if np.any((t == 0.0) & ~np.isclose(rem, 0.0)):
        result["reason"] = "t = 0 row has non-zero removal"
        return result
    positive = t > 0.0
    t_pos = t[positive]
    rem_pos = rem[positive]
    t_pos, inverse = np.unique(t_pos, return_inverse=True)
    rem_pos = np.bincount(inverse, weights=rem_pos) / np.bincount(inverse)
    if len(t_pos) < 3:
        result["reason"] = "fewer than 3 distinct times t > 0"
        return result
    n_below = 0
    for value in rem_pos:
        if value <= 50.0:
            n_below += 1
        else:
            break
    n_use = max(n_below, 3)
    flag = bool(n_use > n_below and np.any(rem_pos[:n_use] > 50.0))
    t_use = t_pos[:n_use]
    depletion = C0 * rem_pos[:n_use] / 100.0
    X = np.column_stack((t_use, -(t_use**2)))
    coef, *_ = np.linalg.lstsq(X, depletion, rcond=None)
    a = float(coef[0])
    if not np.isfinite(a) or a <= 0.0:
        result["reason"] = "initial rate a <= 0"
        return result
    residuals = depletion - X @ coef
    s2 = float(np.sum(residuals**2) / (n_use - 2))
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(X.T @ X)
    se = float(np.sqrt(max(s2 * xtx_inv[0, 0], 0.0)))
    result.update(
        {
            "ok": True,
            "r0": a,
            "se": se,
            "n_used": int(n_use),
            "flag": flag,
            "reason": None,
        }
    )
    return result


def fit_lh(c0, r0):
    """Fit r0 = a*C0 / (1 + K*C0) with a >= 0 and K >= 0.

    The fit uses scaled variables x = C0/max(C0), y = r0/max(r0) and converts
    ``a`` (1/min), ``K`` (L/mol) and their covariance back to SI units.
    ``k = a/K`` (mol/L/min) is derived by the delta method including Cov(a, K).
    The product k*K equals a and is reported directly.

    Returns a dictionary with keys ``ok``, ``reason``, ``a``, ``k``, ``K``,
    ``kK``, their ``*_se`` and 95 % CI half-widths ``*_ci``, ``N``,
    ``distinct_C0`` and ``K_determined``.
    """
    c0 = np.asarray(c0, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    mask = np.isfinite(c0) & np.isfinite(r0) & (c0 > 0.0)
    c0 = c0[mask]
    r0 = r0[mask]
    N = int(len(c0))
    n_distinct = int(len(np.unique(c0)))
    nan = float("nan")
    result = {
        "ok": False,
        "reason": None,
        "a": nan,
        "a_se": nan,
        "a_ci": nan,
        "k": nan,
        "k_se": nan,
        "k_ci": nan,
        "K": nan,
        "K_se": nan,
        "K_ci": nan,
        "kK": nan,
        "kK_se": nan,
        "kK_ci": nan,
        "N": N,
        "distinct_C0": n_distinct,
        "K_determined": False,
    }
    if n_distinct < 3 or N < 3:
        result["reason"] = "need at least 3 distinct C0"
        return result
    Cmax = float(np.max(c0))
    rmax = float(np.max(r0))
    if not np.isfinite(Cmax) or not np.isfinite(rmax) or Cmax <= 0.0 or rmax <= 0.0:
        result["reason"] = "fit did not converge"
        return result
    x = c0 / Cmax
    y = r0 / rmax

    def _model(x_val, a_s, k_s):
        return a_s * x_val / (1.0 + k_s * x_val)

    try:
        popt, pcov = curve_fit(
            _model,
            x,
            y,
            p0=[1.0, 1.0],
            bounds=([0.0, 0.0], [np.inf, np.inf]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
    except Exception:
        result["reason"] = "fit did not converge"
        return result

    a_s, K_s = float(popt[0]), float(popt[1])
    scale_a = rmax / Cmax
    scale_K = 1.0 / Cmax
    a = a_s * scale_a
    K = K_s * scale_K
    cov_a = float(pcov[0, 0]) * scale_a**2
    cov_K = float(pcov[1, 1]) * scale_K**2
    cov_aK = float(pcov[0, 1]) * scale_a * scale_K
    se_a = float(np.sqrt(cov_a)) if np.isfinite(cov_a) and cov_a >= 0.0 else nan
    se_K = float(np.sqrt(cov_K)) if np.isfinite(cov_K) and cov_K >= 0.0 else nan
    df = N - 2
    tcrit = float(_t_dist.ppf(0.975, df))
    a_ci = tcrit * se_a
    K_ci = tcrit * se_K

    # Below this curvature k = a/K is meaningless, and K**4 can underflow to 0.
    if np.isfinite(K) and K * Cmax >= 1e-3:
        k = a / K
        k_var = cov_a / K**2 + (a**2) * cov_K / K**4 - 2.0 * a * cov_aK / K**3
        se_k = float(np.sqrt(max(k_var, 0.0))) if np.isfinite(k_var) else nan
    else:
        k = nan
        se_k = nan
    k_ci = tcrit * se_k
    K_determined = bool(
        np.isfinite(K) and np.isfinite(K_ci) and K > 0.0 and K_ci < K and K * Cmax >= 1e-3
    )
    result.update(
        {
            "ok": True,
            "reason": None,
            "a": a,
            "a_se": se_a,
            "a_ci": a_ci,
            "k": k,
            "k_se": se_k,
            "k_ci": k_ci,
            "K": K,
            "K_se": se_K,
            "K_ci": K_ci,
            "kK": a,
            "kK_se": se_a,
            "kK_ci": a_ci,
            "N": N,
            "distinct_C0": n_distinct,
            "K_determined": K_determined,
        }
    )
    return result
