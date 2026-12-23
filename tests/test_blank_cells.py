# tests/test_blank_cells.py
# Regression tests for blank cells, row alignment and replicate last rows.
import io
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

st = pytest.importorskip("streamlit")
st.set_page_config = lambda *args, **kwargs: None

import app_ods  # noqa: E402

BASE_T = [0, 15, 30, 45, 60, 90, 120]
BASE_R = [0, 25, 44, 58, 68, 81, 88]


class _Upload(io.BytesIO):
    def __init__(self, data, name="data.csv"):
        super().__init__(data)
        self.name = name


def _csv(times, rems, removal_col="CatA Removal (%)"):
    lines = [f"Time (min),{removal_col}"]
    for t, r in zip(times, rems):
        ts = "" if t is None else str(t)
        rs = "" if r is None else str(r)
        lines.append(f"{ts},{rs}")
    return ("\n".join(lines) + "\n").encode()


def _mock_st(weight=False, slider=1.0, button_text="Run"):
    stm = MagicMock()
    stm.session_state = {}
    stm.columns.side_effect = lambda n, *a, **k: [
        MagicMock() for _ in range(n if isinstance(n, int) else len(n))
    ]
    stm.button.side_effect = lambda label="", *a, **k: button_text in str(label)
    if weight:
        stm.checkbox.side_effect = lambda label="", *a, **k: "Weight the fit" in str(label)
    else:
        stm.checkbox.return_value = False
    stm.multiselect.return_value = []
    stm.slider.return_value = slider
    stm.progress.return_value = MagicMock()
    return stm


def _upload_bytes(times, rems, cols=("CatA Removal (%)",)):
    lines = ["Time (min)," + ",".join(cols)]
    for i in range(len(times)):
        row = ["" if times[i] is None else str(times[i])]
        for col_vals in rems:
            val = col_vals[i]
            row.append("" if val is None else str(val))
        lines.append(",".join(row))
    return ("\n".join(lines) + "\n").encode()


def _cfg():
    return {
        "C0": 500.0 / 32.06 / 1000.0,
        "c0_unit": "ppmS",
        "mw_poll": 184.26,
        "n_sulfur": 1,
        "rho": 0.684,
        "ppms_volumetric": True,
        "V_fuel": 0.01,
        "m_cat": 0.01,
        "O_S": 4.0,
        "temp_C": 25.0,
        "fig_journal": None,
        "fig_width": "single",
        "solvent_name": "n-Heptane",
    }


def _scenarios():
    r_mid = list(BASE_R)
    r_mid[3] = None
    r_last = list(BASE_R)
    r_last[6] = None
    t_mid = list(BASE_T)
    t_mid[3] = None
    return {
        "blank_rem_mid": (
            _csv(BASE_T, r_mid),
            _csv(BASE_T[:3] + BASE_T[4:], BASE_R[:3] + BASE_R[4:]),
        ),
        "blank_rem_last": (
            _csv(BASE_T, r_last),
            _csv(BASE_T[:-1], BASE_R[:-1]),
        ),
        "blank_time": (
            _csv(t_mid, BASE_R),
            _csv(BASE_T[:3] + BASE_T[4:], BASE_R[:3] + BASE_R[4:]),
        ),
    }


def _find_df(stm, pred):
    for call in stm.dataframe.call_args_list:
        if call.args and isinstance(call.args[0], pd.DataFrame) and pred(call.args[0]):
            return call.args[0]
    return None


def _fig_data(stm):
    out = []
    for call in stm.pyplot.call_args_list:
        if not call.args:
            continue
        ax = call.args[0].axes[0]
        if ax.lines:
            out.append(("line", list(ax.lines[0].get_ydata()), ax.get_title()))
        elif ax.patches:
            out.append(("bars", [p.get_height() for p in ax.patches], ax.get_title()))
    return out


def _run_tab1(data, monkeypatch, weight=False):
    stm = _mock_st(weight=weight)
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_kinetics(_cfg(), _Upload(data))
    df = _find_df(stm, lambda d: "Selected model" in d.columns)
    cols = [c for c in ["Catalyst", "Selected model", "k", "R²", "AICc", "n (fitted)"] if c in df]
    return df[cols].to_dict("records")


def _run_tab2(data, monkeypatch):
    stm = _mock_st()
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_linearization(_cfg(), _Upload(data))
    df = _find_df(stm, lambda d: "Catalyst" in d.columns and "Zero-order" in d.columns)
    return df.to_dict("records")


def _run_tab3(data, monkeypatch):
    stm = _mock_st()
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_removal(_cfg(), _Upload(data))
    return _fig_data(stm)


def _run_tab4(data, option, monkeypatch):
    stm = _mock_st()

    def radio_side(label="", *a, **k):
        if "Catalyst type" in str(label):
            return (
                "Option B — Carbon-based / Metal-free  (mass-normalized TOF)"
                if option == "B"
                else "Option A — Metal / Metal Oxide  (site-based TON & TOF)"
            )
        if "active site density" in str(label).lower():
            return "Option 1 — Direct input (from TPD / TPR / chemisorption / titration)"
        return ""

    def num_side(label="", *a, **k):
        if "BET (m²/g)" in str(label):
            return 250.0
        return float(k.get("value", 0.5) or 0.0)

    stm.radio.side_effect = radio_side
    stm.number_input.side_effect = num_side
    stm.selectbox.return_value = "Formula-based"
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_ton_tof(_cfg(), _Upload(data))
    df = _find_df(
        stm,
        lambda d: (
            "Catalyst" in d.columns
            and ("TON" in d.columns or "TOF_mass_avg (µmol·g⁻¹·min⁻¹)" in d.columns)
        ),
    )
    return df.to_dict("records")


def _run_tab6(data, monkeypatch):
    stm = _mock_st()
    stm.radio.return_value = "No — use stoichiometric assumption (2 mol H₂O₂ per mol DBT)"
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_oxidant_efficiency(_cfg(), _Upload(data))
    df = _find_df(stm, lambda d: "Catalyst" in d.columns and "η (%)" in d.columns)
    return df.to_dict("records")


def _run_tab9(data, monkeypatch):
    stm = _mock_st()

    def sel_side(label="", options=None, *a, **k):
        if "catalyst" in str(label).lower():
            return "CatA Removal (%)"
        if "model" in str(label).lower():
            return "Pseudo-first"
        return options[0] if options else None

    stm.selectbox.side_effect = sel_side
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_residuals(_cfg(), _Upload(data))
    metrics = [(c.args[0], c.args[1]) for c in stm.metric.call_args_list if len(c.args) >= 2]
    csvs = [c.args[1] for c in stm.download_button.call_args_list if len(c.args) >= 2]
    return metrics, csvs[0] if csvs else None


_RUNNERS = {
    "tab1": _run_tab1,
    "tab2": _run_tab2,
    "tab3": _run_tab3,
    "tab4A": lambda d, mp: _run_tab4(d, "A", mp),
    "tab4B": lambda d, mp: _run_tab4(d, "B", mp),
    "tab6": _run_tab6,
    "tab9": _run_tab9,
}


@pytest.mark.parametrize("scenario", list(_scenarios()))
@pytest.mark.parametrize("tab", list(_RUNNERS))
def test_blank_cell_matches_deleted_row(scenario, tab, monkeypatch):
    blank_data, deleted_data = _scenarios()[scenario]
    runner = _RUNNERS[tab]
    baseline = runner(deleted_data, monkeypatch)
    result = runner(blank_data, monkeypatch)
    assert result == baseline


def test_two_catalysts_blank_in_one_leaves_other_unchanged(monkeypatch):
    t = BASE_T
    rem_a = BASE_R
    rem_b = [0, 22, 41, 59, 74, 87, 94]
    rem_b_blank = list(rem_b)
    rem_b_blank[3] = None
    base = _upload_bytes(t, [rem_a, rem_b], ("CatA Removal (%)", "CatB Removal (%)"))
    blank = _upload_bytes(t, [rem_a, rem_b_blank], ("CatA Removal (%)", "CatB Removal (%)"))
    base_tab1 = pd.DataFrame(_run_tab1(base, monkeypatch)).set_index("Catalyst")
    blank_tab1 = pd.DataFrame(_run_tab1(blank, monkeypatch)).set_index("Catalyst")
    assert blank_tab1.loc["CatA"].equals(base_tab1.loc["CatA"])
    base_tab4 = pd.DataFrame(_run_tab4(base, "A", monkeypatch)).set_index("Catalyst")
    blank_tab4 = pd.DataFrame(_run_tab4(blank, "A", monkeypatch)).set_index("Catalyst")
    assert blank_tab4.loc["CatA"].equals(base_tab4.loc["CatA"])


def test_weighted_fit_with_blank_removal_keeps_sigma_aligned(monkeypatch):
    r_mid = list(BASE_R)
    r_mid[3] = None
    sd_vals = [1.0 + r / 100.0 for r in BASE_R]
    data = (
        "Time (min),CatA Removal (%),CatA Removal SD (%)\n"
        + "\n".join(f"{t},{'' if r is None else r},{s}" for t, r, s in zip(BASE_T, r_mid, sd_vals))
        + "\n"
    ).encode("utf-8")
    stm = _mock_st(weight=True)
    monkeypatch.setattr(app_ods, "st", stm)
    calls = []
    real_fit = app_ods._fit_nonlinear

    def spy(time, Ct, C0, sigma=None):
        calls.append((np.asarray(time, dtype=float), np.asarray(Ct, dtype=float), sigma))
        return real_fit(time, Ct, C0, sigma=sigma)

    monkeypatch.setattr(app_ods, "_fit_nonlinear", spy)
    app_ods._tab_kinetics(_cfg(), _Upload(data))
    main_time, main_ct, main_sigma = calls[0]
    assert len(main_time) == len(main_ct) == len(main_sigma) == 6
    c0 = _cfg()["C0"]
    kept_rem = np.array(BASE_R[:3] + BASE_R[4:], dtype=float)
    expected_sigma = c0 * (1.0 + kept_rem / 100.0) / 100.0
    assert np.allclose(main_sigma, expected_sigma)


def test_replicate_last_time_saturation_check_gets_equal_length_arrays(monkeypatch):
    t = [0, 15, 30, 45, 60, 90, 90]
    rem = [0, 25, 44, 58, 68, 81, 82]
    sd = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    data = (
        "Time (min),CatA Removal (%),CatA Removal SD (%)\n"
        + "\n".join(f"{ti},{ri},{si}" for ti, ri, si in zip(t, rem, sd))
        + "\n"
    ).encode("utf-8")
    stm = _mock_st(weight=True)
    monkeypatch.setattr(app_ods, "st", stm)
    calls = []
    real_fit = app_ods._fit_nonlinear

    def spy(time, Ct, C0, sigma=None):
        calls.append((np.asarray(time, dtype=float), np.asarray(Ct, dtype=float), sigma))
        return real_fit(time, Ct, C0, sigma=sigma)

    monkeypatch.setattr(app_ods, "_fit_nonlinear", spy)
    app_ods._tab_kinetics(_cfg(), _Upload(data))
    assert len(calls) >= 2
    for time, ct, sigma in calls:
        assert len(time) == len(ct)
        if sigma is not None:
            assert len(sigma) == len(time)
    sat_time = calls[1][0]
    assert len(sat_time) == 4
    assert not np.any(sat_time == 90.0)


def test_loader_warning_names_column_and_ignores_empty_rows(monkeypatch):
    stm = _mock_st()
    monkeypatch.setattr(app_ods, "st", stm)

    def warnings():
        return [str(c.args[0]) for c in stm.warning.call_args_list if c.args]

    def load(data):
        stm.warning.reset_mock()
        app_ods._load_kinetic_data(_Upload(data))
        return warnings()

    complete = _csv(BASE_T, BASE_R)
    assert load(complete) == []

    r_mid = list(BASE_R)
    r_mid[3] = None
    w_rem = load(_csv(BASE_T, r_mid))
    assert any("CatA Removal (%)" in w and "1" in w for w in w_rem)

    t_mid = list(BASE_T)
    t_mid[3] = None
    w_time = load(_csv(t_mid, BASE_R))
    assert any("Time (min)" in w and "1" in w for w in w_time)

    r_text = list(BASE_R)
    r_text[4] = "oops"
    w_text = load(_csv(BASE_T, r_text))
    assert any("CatA Removal (%)" in w for w in w_text)

    empty_row = (
        "Time (min),CatA Removal (%)\n"
        + "\n".join(f"{ti},{ri}" for ti, ri in zip(BASE_T, BASE_R))
        + "\n,\n"
    ).encode("utf-8")
    assert load(empty_row) == []


def _run_tab8(mid_data, monkeypatch, mid_name="t40.csv"):
    stm = _mock_st(button_text="Arrhenius")
    stm.file_uploader.return_value = [
        _Upload(_csv(BASE_T, [0, 10, 19, 27, 34, 45, 52]), "t20.csv"),
        _Upload(mid_data, mid_name),
        _Upload(_csv(BASE_T, [0, 45, 68, 81, 89, 96, 98]), "t60.csv"),
    ]
    stm.number_input.side_effect = lambda label="", *a, **k: (
        20.0 if "t20" in str(label) else 40.0 if "t40" in str(label) else 60.0
    )
    stm.selectbox.return_value = "Pseudo-first"
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_arrhenius(_cfg())
    df = _find_df(stm, lambda d: "Eₐ (kJ/mol)" in d.columns)
    return df.to_dict("records")


@pytest.mark.parametrize("scenario", ["blank_rem_mid", "blank_rem_last", "blank_time"])
def test_arrhenius_blank_matches_deleted_row_with_three_temperatures(scenario, monkeypatch):
    blank_data, deleted_data = _scenarios()[scenario]
    blank = _run_tab8(blank_data, monkeypatch)
    deleted = _run_tab8(deleted_data, monkeypatch)
    assert blank == deleted
    assert isinstance(blank[0]["Eₐ (kJ/mol)"], float)


def _two_catalyst_unequal_end_data(blank_last=False):
    rem_a = BASE_R
    rem_b = [0, 22, 41, 59, 74, 87, 94]
    if blank_last:
        rem_b = list(rem_b)
        rem_b[-1] = None
    return _upload_bytes(BASE_T, [rem_a, rem_b], ("CatA Removal (%)", "CatB Removal (%)"))


def _tab3_details(data, monkeypatch):
    stm = _mock_st()
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_removal(_cfg(), _Upload(data))
    fig = stm.pyplot.call_args_list[-1].args[0]
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    captions = [str(c.args[0]) for c in stm.caption.call_args_list if c.args]
    return ax.get_title(), labels, captions


def test_tab3_different_end_times_note_and_labels(monkeypatch):
    title, labels, captions = _tab3_details(_two_catalyst_unequal_end_data(True), monkeypatch)
    assert "120 min" not in title
    assert any("120 min" in label for label in labels)
    assert any("90 min" in label for label in labels)
    assert app_ods.END_TIME_NOTE in captions

    title, labels, captions = _tab3_details(_two_catalyst_unequal_end_data(False), monkeypatch)
    assert title == "Desulfurization efficiency at t = 120 min"
    assert app_ods.END_TIME_NOTE not in captions


def _tab6_captions(data, monkeypatch):
    stm = _mock_st()
    stm.radio.return_value = "No — use stoichiometric assumption (2 mol H₂O₂ per mol DBT)"
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_oxidant_efficiency(_cfg(), _Upload(data))
    return [str(c.args[0]) for c in stm.caption.call_args_list if c.args]


def test_tab6_different_end_times_caption(monkeypatch):
    captions = _tab6_captions(_two_catalyst_unequal_end_data(True), monkeypatch)
    assert app_ods.END_TIME_NOTE in captions
    captions = _tab6_captions(_two_catalyst_unequal_end_data(False), monkeypatch)
    assert app_ods.END_TIME_NOTE not in captions


def test_arrhenius_catalyst_missing_in_first_file_only(monkeypatch):
    files = [
        _Upload(
            _upload_bytes(
                BASE_T,
                [[0, 8, 15, 22, 28, 38, 45], [None] * len(BASE_T)],
                ("CatA Removal (%)", "CatB Removal (%)"),
            ),
            "t20.csv",
        ),
        _Upload(
            _upload_bytes(
                BASE_T,
                [[0, 25, 44, 58, 68, 81, 88], [0, 22, 41, 59, 74, 87, 94]],
                ("CatA Removal (%)", "CatB Removal (%)"),
            ),
            "t40.csv",
        ),
        _Upload(
            _upload_bytes(
                BASE_T,
                [[0, 45, 68, 81, 89, 96, 98], [0, 41, 66, 82, 91, 97, 99]],
                ("CatA Removal (%)", "CatB Removal (%)"),
            ),
            "t60.csv",
        ),
        _Upload(
            _upload_bytes(
                BASE_T,
                [[0, 62, 82, 91, 96, 98, 99], [0, 58, 80, 89, 95, 98, 99]],
                ("CatA Removal (%)", "CatB Removal (%)"),
            ),
            "t80.csv",
        ),
    ]
    stm = _mock_st(button_text="Arrhenius")
    stm.file_uploader.return_value = files
    stm.number_input.side_effect = lambda label="", *a, **k: (
        20.0
        if "t20" in str(label)
        else 40.0
        if "t40" in str(label)
        else 60.0
        if "t60" in str(label)
        else 80.0
    )
    stm.selectbox.return_value = "Pseudo-first"
    monkeypatch.setattr(app_ods, "st", stm)
    app_ods._tab_arrhenius(_cfg())
    df = _find_df(stm, lambda d: "Eₐ (kJ/mol)" in d.columns)
    rows = {r["Catalyst"]: r for r in df.to_dict("records")}
    assert set(rows) == {"CatA Removal (%)", "CatB Removal (%)"}
    assert rows["CatA Removal (%)"]["n_T"] == 4
    assert rows["CatB Removal (%)"]["n_T"] == 3
    assert isinstance(rows["CatA Removal (%)"]["Eₐ (kJ/mol)"], float)
    assert isinstance(rows["CatB Removal (%)"]["Eₐ (kJ/mol)"], float)
