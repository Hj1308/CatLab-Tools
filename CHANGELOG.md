# Changelog

## Unreleased

### Added
- **Tab 10 — Design of Experiments.** Generates randomised run sheets for
  Box-Behnken (3–5 factors), face-centred or rotatable central composite and
  2-level factorial designs with centre points, in real units with coded columns.
  The completed sheet is fitted with a linear, interaction or quadratic response
  surface (`catlab/doe.py`, numpy/scipy only): coefficients ± SE and p in coded
  units, R², adjusted and predicted R² (PRESS), the model F-test, lack of fit
  against pure error, and a centre-point curvature test for 2-level designs.
  Terms the design cannot estimate are dropped and named. The optimum is searched
  inside the studied box and reported with a 95 % CI of the mean; an optimum on
  the edge, predicted removal above 100 %, and a response capped near 100 % are
  flagged. Statistics agree with statsmodels OLS and `anova_lm` to 1e-9.
- **Journal-format figure export.** A sidebar "Figure export" setting (Screen only /
  ACS / RSC / Elsevier, single or double column; 1.5-column for Elsevier) adds
  PDF and TIFF downloads under the main plots of Tabs 1, 3, 8, 9 and 10. The
  download is a copy of the screen figure resized to the printed column width
  (ACS 8.46 / 17.78 cm, RSC 8.3 / 17.1 cm, Elsevier 9 / 14 / 19 cm), with 7.5 pt
  text (7 pt tick labels), inward ticks and scaled lines; the PDF keeps text
  editable and the TIFF is LZW at the journal's resolution (600 dpi ACS/RSC,
  1000 dpi Elsevier). An automatic check warns about text below the publisher's
  minimum, bar charts whose axis does not start at 0, and series that would look
  identical in grayscale. New module `catlab/figures.py`. The figure copy works on
  matplotlib 3.7–3.11 and on Python 3.14 (whose pickle rejects the `itertools.count`
  inside categorical-axis units), and CI now runs Python 3.10–3.14.
- **Tab 11 — Initial rate vs C0 (L-H).** Adds a new tab and `catlab/initial_rate.py` to estimate r0 from early-time no-intercept fits, fit r0 = a·C0/(1+K·C0), and report k·K with k and K only when K is determined.
- **SD-weighted fits in Tab 1.** Optional `1/SD²` weighting from `Cat-A Removal SD (%)` columns (off by default), with SD error bars, weighted AICc, unweighted R², and an unweighted note in Tabs 4, 8 and 9; a catalyst with a missing or zero SD on a used point is fitted unweighted with a warning.

### Changed
- Arrhenius tab now defaults to Pseudo-first-order and reports Eₐ as "N/A — mixed models" when Best (AICc) selects different models at different temperatures.
- Arrhenius fits are now weighted by each k standard error when all are valid (unweighted otherwise), and the Fit column shows which was used.
- Interpretation guide replaces the unsourced Eₐ bands with a note on the L-H k_LH constant and Power-Law units.
- Tab 1 now shows Akaike weights, lists models with ΔAICc ≤ 2, renames the column to "Selected model", and adds an expander with ΔAICc and Akaike weights for all models.
- Reworded the mass-normalized TOF description.
- Renamed user-visible "Best model" wording to "selected model" and added an "Uncertainty" column ("fit SE, single series") to the Tab 1 summary.
- Show TOF₀ before the stopping-time-dependent average TOF in Tab 4, with an "Average values (depend on the stopping time)" heading above the Option B average charts.

### Fixed
- **Value ± SE is rounded per GUM.** `_fmt_pm` printed every mantissa with two
  decimals, so an SE of 0.012 showed as ± 0.01 (understated by about 20 %) and a
  value was quoted beyond its own uncertainty ((4.95 ± 2.49) × 10⁻² instead of
  (5.0 ± 2.5) × 10⁻²). The SE is now rounded to two significant digits when it
  starts with 1 or 2 and to one otherwise, and the value to the same decimal place
  (JCGM 100:2008, 7.2.6). Fitted values are unchanged; the `k (±SE)` text in the
  Tab 1 tables and in their CSV download now carries the GUM-rounded digits. The
  Tab 8 Arrhenius title uses the same rule via the new `fmt_unc`.
- Replaced deprecated pandas `ExcelFile.parse` calls with `pd.read_excel` in the ODS workbook reader.
- Residual diagnostics now use the residual standard error for standardised residuals and replace overconfident normality and outlier messages with wording that reflects the limited power at small n.
- **Blank cells no longer shift rows or crash tabs.** Tab 9 (blank removal) and other tabs (blank time) could show wrong values without a message; Tabs 1-4 and 8 could stop with an exception on blank cells. Each catalyst is now paired with its own finite time/removal rows, blank or text cells are reported with the column and row count, and replicate rows at the last time stay aligned in the Tab 1 saturation check.

## v3.8.0 (2026-10-02)

### Added
- **Tab 1 warns when there are too few points for model selection.** When a
  catalyst has fewer than `MIN_FIT_POINTS` informative data points (the t=0
  anchor excluded), the summary shows a warning that AICc over-penalises
  two-parameter models and cannot evaluate three-parameter ones. The summary
  table now also reports `n (fitted)` per catalyst.
- **Tab 2 flags linearisation intercepts that contradict the model.** The
  Pseudo-first and Pseudo-second-order linearisations are checked against their
  theoretical intercepts (0 and 1/C₀, 95 % CI, t = 0 anchor excluded). A PFO
  line that does not pass through the origin warns about a fast initial removal
  step; a PSO mismatch is noted only when the straight line fits (R² ≥ 0.95).
- **New kinetic model: "Pseudo-first (initial drop)".** Fits
  C(t) = A·C₀·e^(−kt) to model a fast initial removal (rapid adsorption or a
  fast initial reaction) followed by first-order decay. A = 1 recovers plain
  PFO; the reported "initial drop" is 100·(1 − A).

### Fixed
- **CSV uploads work in every tab.** All tabs read the same uploaded file and
  `read_csv` left the cursor at its end, so on a CSV upload every tab after the
  first showed "Cannot read file: Could not determine delimiter". The loader now
  rewinds the file first. Excel uploads were not affected.
- The app header and browser-tab title showed "v3.5.3"; they now read
  `catlab.__version__`.

## v3.7.0 (2026-10-01)

### Added
- **The app warns when the time column is not in minutes.** A header that
  looks like hours or seconds ("(h)", "[hrs]", "t/h", "48h", "(s)", "sec") triggers a
  warning reminding the user that all rate constants assume minutes.

### Fixed
- **The t=0 point no longer inflates the statistics.** C₀ is locked in every
  model, so a (t=0, C₀) point is fitted exactly by construction. It used to
  count as data: n rose by one, R² rose, and AICc gaps between models shrank
  (on a noisy PFO curve the L-H gap fell from 6.0 to 4.4, inside reach of the
  2.5 parsimony window). Such points are now left out of fitting, R², AICc,
  the auto-saturation floor and the Tab 9 residual statistics. "Auto-add t=0"
  is now display-only. A t=0 point below C₀ (e.g. after dark adsorption) is
  still fitted.
- **Manual exclusion works for fractional times.** Tab 1 built the exclusion
  labels with `int()`, so excluding 7.5 min matched nothing (or removed a
  7 min point instead). Times are now shown and matched exactly, here and in
  the raw-data table and saturation messages.
- Removed the unused `openai` dependency from `requirements.txt`.

### Changed
- **Langmuir-Hinshelwood uses its exact closed form.** C(t) = W(K·C₀·e^(K·C₀−k·K·t))/K
  (Lambert W) replaces `odeint` (rtol 1e-6), whose error was far above the fit
  tolerance (gtol 1e-10) and made the finite-difference Jacobian noisy.
  Agrees with a 50-digit mpmath reference to ~1e-15 relative. Eley-Rideal
  uses its closed form C₀·e^(−k·K·t); `odeint` is no longer imported.
- **Double-Exponential: k1 is always the fast rate.** The fit could return
  k1 < k2 while the column said "k1 (fast)"; the pair is now swapped with
  A → 1−A. `k2` and `k2_se` are reported too.
- **`_fit_nonlinear` is table-driven.** Nine copied try/except blocks are now
  one model-spec table and one loop; output is bit-for-bit identical
  (golden-master test, `tests/test_golden_master.py`).
- **Scientific helpers moved out of the UI.** `_C0_both`, `_initial_tof_site`,
  `_initial_tof_mass`, `_arrhenius_ci` and `c_to_user` now live in
  `catlab/metrics.py` (no Streamlit import) with their own tests.

### Removed
- **Eley-Rideal model removed.** Under excess oxidant its rate law
  `dC/dt = -k_ER·K·C` is Pseudo-first-order with an extra unidentifiable
  parameter, so it only confused the results table. `BEST_MODEL_EXCLUDE` is
  kept as an empty extension point.

## v3.6.0 (2026-09-25)

### Fixed
- **One model-selection rule.** `KineticsAnalyser.best_fit()` selected by
  max(R²) over four models while the app selected by AICc over nine, so the
  same data could yield two different model names. `best_fit()` now uses the
  app's AICc selection over the full portfolio. On a synthetic L-H curve the
  package previously returned Zero-order (ΔAICc = 27.5); both now return L-H.
  The linearised Lagergren fit remains available as a diagnostic but is no
  longer a selection candidate, because its R² is on a different dependent
  variable.
- **Tab 2 no longer ranks models by linear R².** The linearisations use
  different dependent variables (C, ln(C₀/C), 1/C), so their R² values are not
  comparable. The table is now labelled a diagnostic. Its exclusion list
  (Elovich, Double-Exponential) was also out of step with Tab 1, and an
  unsourced claim that PSO and L-H are "more physically meaningful" was removed.
- **Auto-saturation is no longer attributed to Simonin (2016).** The rule uses
  the last observed removal as its own reference, so any setting below 1.0
  drops exactly one point; Simonin's criterion needs an independently measured
  equilibrium capacity. The slider, messages and README now say so.
- Excluded time points are reported exactly (77.5 min was shown as 77).
- `catlab.__version__` now matches the release (it said 1.1.0).
- `_get_valid_models()` no longer raises `KeyError` on a partial results dict.
- The release workflow now extracts this file's section for the release notes
  (it produced an empty body).

### Added
- **Initial-rate TOF in Tab 4** (`TOF_0`, from the fitted r₀) alongside the
  whole-run average, which depends on when the run was stopped. On synthetic
  data with the same k, runs stopped at 50 % and 90 % conversion gave average
  TOFs of 3.38 and 1.83 h⁻¹; the initial-rate TOF was 4.68 h⁻¹ for both.
  Existing columns are renamed `TOF_avg` / `TOF_mass_avg`. Avrami and
  Double-Exponential have no defined initial rate and report N/A.
- `best_fit()` also returns `aicc`, `delta_aicc`, `weight`, `n_params` and
  `selection_criterion`; `run_ods_analysis()` gains three summary columns.
- README: Kostoglou & Karapantsios (2022) on linearised versus non-linear
  fitting.
- Tests: 83 → 104.

### Note
- No rate constant, R², AIC, AICc or Akaike weight changes for any model; what
  changes is which model is named and how results are labelled.

## v3.5.5 (2026-08-16)

### Fixed
- AICc now correctly counts sigma^2 as an estimated parameter (K = p+1,
  Burnham & Anderson 2002 Sec 2.2).
- N_PARAMS["Double-Exponential"] corrected from 4 to 3 (k1, k2, A fitted;
  C0 locked).
- Arrhenius confidence intervals now use t(0.975, df=n_T-2) instead of a
  hardcoded z=1.96; 2-point fits (df=0) report point estimate only with
  an explicit warning.
- MIN_FIT_POINTS raised to 6 and an off-by-one fixed in
  _auto_saturation_exclusions that could let the retained dataset fall to
  2 points, silently making AICc infinite for every model. Clamping is
  now surfaced in the UI and in fitting_summary.csv.

### Changed
- _best_model selection is now purely AICc-based (fewest parameters, then
  lowest AICc); removed the hard-coded Pseudo-second-order preference.
- Added akaike_weights() reporting delta_i and w_i over the candidate set.

### Added
- Validation harness rewrite (tests/validation/model_recovery.py):
  deterministic per-task RNG, parallel execution with checkpointing and
  resume, paired cutoff sweep across 8 kinetic archetypes.
- 6 new tests (AICc boundaries, saturation floor, harness determinism,
  timing-report correctness).

## v3.5.4 (2026-08-10)

### Changed
- **`catlab/ods_kinetics._fit_kinetics`** now delegates to the shared nonlinear
  least-squares engine (`catlab/kinetics_engine._fit_nonlinear`) instead of
  performing its own linearised `linregress` fits. Linearised regression on
  transformed variables (ln(C), 1/C) systematically biases parameter estimates
  when the data contain even moderate noise (Kostoglou & Karapantsios,
  *Colloids Interfaces* 2022). Across 200 synthetic replicates with ±3 % noise
  the nonlinear engine reduces mean rate-constant error from 5.7 % to 4.0 %
  (pseudo-first-order) and from 2.3 % to 1.9 % (pseudo-second-order). The
  diagnostic plots (zero/first/second-order linearised views) now draw the
  through-origin line y = k·t using the reported nonlinear rate constant,
  guaranteeing the plotted slope matches the reported number.

## v3.5.3
- Power-Law n>1 bug fix
- Eley-Rideal excluded from auto-selection
- Arrhenius composite-k warning; CSV auto-separator; Tab 4 Option B
  mass-normalized TOF for carbon catalysts

## v3.5.2
- Auto-saturation detection (8%/15% thresholds)
- Per-catalyst point exclusion in Tab 1
- Linearized plots based on best model

## v3.5.1
- Power-Law numerical stability
- Tab 8 savefig fix
- Model classification in assumptions

## v3.5.0
- ppmS volumetric default (no density)
- AICc model selection; Pseudo-second-order rename
- Residual diagnostics ddof fix

## v3.4
- Tab 8 Arrhenius multi-temperature
- Tab 9 residual diagnostics

## v3.3
- L-H t½ analytical fix
- Centralised data loader
- Shared file uploader

## v3.2
- ppmS/ppm dual C₀ display
- Solvent selector
- Oxidant efficiency tab

## v3.0 (2026-06-15)

### New Features
- `app_ods.py`: k ± SE from covariance matrix for all kinetic models
- `app_ods.py`: r₀ (initial reaction rate) — model-independent activity metric
- `app_ods.py`: Langmuir-Hinshelwood (L-H) as 5th kinetic model (scipy ODE)
- `app_ods.py`: Tab 5 — Parameter Effect module
- `app_ods.py`: Tab 6 — Oxidant Efficiency (η H₂O₂ %)
- `app_ods.py`: Tab 7 — Condition Comparison (Thermal vs UV vs ECODS)
- `README.md`: Full v3.0 documentation

## v2.0
- Fixed Elovich t½ (was hard-coded to NaN)
- Per-sheet error handling in kinetics tab
- TOF/TON module
- Reusability module

## v1.4
- Initial public release
