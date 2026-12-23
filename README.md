# CatLab-Tools 🔬

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20753373.svg)](https://doi.org/10.5281/zenodo.20753373)
![Version](https://img.shields.io/badge/version-v3.8.0-blue?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![CI](https://github.com/Hj1308/CatLab-Tools/actions/workflows/ci.yml/badge.svg)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ods-kinetics.streamlit.app)

**ODS Calculation Suite — v3.8.0**
Author: [Hoda Jafari](https://github.com/Hj1308) | MIT License

---

## What is CatLab-Tools?

A Streamlit-based web application for **oxidative desulfurization (ODS) kinetic analysis**.
Designed for PhD-level catalysis research — covers nonlinear kinetic fitting, activity metrics,
residual diagnostics, Arrhenius analysis, and condition comparison.

Developed and validated for **graphene-like metal-free catalysts** derived from spent coffee grounds,
covering thermal ODS, photocatalytic (PODS/UV), and electrochemical (ECODS) conditions.

---

## 🚀 Quick Start

```bash
git clone https://github.com/Hj1308/CatLab-Tools.git
cd CatLab-Tools
pip install -r requirements.txt
streamlit run app_ods.py
```

Alternatively, install the package with its app extras (or an exact reproduction
via the lock file):

```bash
pip install -e .[app]
# or, for an exact reproduction of the verified dependency set:
pip install -r requirements-lock.txt
```

---

## 📑 Modules (Tabs)

| Tab | Module | Description |
|-----|--------|-------------|
| 1 | **Kinetic Fitting** | Fit 9 kinetic models, AICc model selection, k±SE, r₀, t½ |
| 2 | **Linearization** | Linear transforms (1/C vs t, ln(C₀/C) vs t) with best-model summary |
| 3 | **Removal Efficiency** | Desulfurization efficiency (%) vs time + bar chart |
| 4 | **TON / TOF** | Option A: site-based (metal catalysts) · Option B: mass-normalized (carbon-based) |
| 5 | **Parameter Effect** | Simulate X%, k, t½ vs concentration, mass, temperature, O/S ratio |
| 6 | **Oxidant Efficiency** | H₂O₂ utilisation efficiency (η%) |
| 7 | **Condition Comparison** | Side-by-side k/t½/r₀ across conditions |
| 8 | **Arrhenius Analysis** | Multi-temperature Ea & A with 95% confidence intervals |
| 9 | **Residual Diagnostics** | Shapiro-Wilk, runs test, Q-Q plot, outlier detection |
| 10 | **Design of Experiments** | Box-Behnken / CCD / 2-level factorial run sheets; quadratic response surface with lack-of-fit, predicted R² and optimum |

**Figure export.** Choose a journal format in the sidebar (*Figure export*) to get
PDF/TIFF downloads sized to that journal's column width under the main plots.
Check the journal's own author guidelines before submission.

---

## 📐 Kinetic Models (Tab 1)

Model selected automatically by **AICc** (small-sample corrected AIC) with parsimony rule.
All models fitted by nonlinear least squares with C₀ locked.

| Model | Integrated Rate Law | t½ | Class |
|-------|--------------------|----|-------|
| Zero-order | $C_t = C_0 - k_0 t$ | $C_0 / (2k_0)$ | Simplified |
| Pseudo-first-order | $C_t = C_0\, e^{-k_{app}t}$ | $\ln 2 / k_{app}$ | Simplified |
| Pseudo-first (initial drop) | $C_t = A\,C_0\, e^{-k t}$ | $\ln(2A)/k$ | Semi-empirical |
| Pseudo-second-order | $C_t = C_0 / (1 + k_2 C_0 t)$ | $1 / (k_2 C_0)$ | Simplified |
| Elovich | $C_t = C_0 - \frac{1}{\beta}\ln(1+\alpha\beta t)$ | $(e^{C_0\beta/2}-1)/(\alpha\beta)$ | Phenomenological |
| Langmuir-Hinshelwood | $dC/dt = -k_{LH} K C / (1+KC)$ (ODE) | $\ln2/(k_{LH}K) + C_0/(2k_{LH})$ | Mechanistic |
| Power-Law | $C_t = [C_0^{1-n} - k(1-n)t]^{1/(1-n)}$ | analytical | Empirical |
| Avrami | $C_t = C_0 \exp(-k t^n)$ | — | Phenomenological |
| Double-Exponential | $C_t = C_0[A e^{-k_1 t} + (1-A)e^{-k_2 t}]$ | — | Phenomenological |

> Eley-Rideal was removed in v3.7.0: under excess oxidant its rate law is
> Pseudo-first-order with an extra unidentifiable parameter.

> **Auto-saturation detection:** Tab 1 offers a user-adjustable **fractional-uptake
> cutoff** after Simonin (2016): any point whose removal exceeds a chosen fraction
> of the final/equilibrium removal value is excluded before fitting. Simonin
> originally proposed an **85% cutoff** to reduce artificial pseudo-second-order
> dominance in simple two-model (PFO/PSO) adsorption studies.
>
> **Default = 1.0 (disabled).** Two independent reasons:
>
> 1. Simonin's criterion targets *linearised* PFO/PSO fitting, where
>    near-equilibrium points align spuriously in a t/q vs t plot and
>    inflate PSO's r². CatLab fits non-linearly, so this failure mode
>    does not arise.
> 2. Simonin's F(t) = q(t)/q_e requires an independently measured
>    equilibrium capacity. The current implementation substitutes the
>    last observed point, which is not equivalent.
>
> Internal validation on synthetic ground-truth curves (8 archetypes ×
> 200 seeds = 1600 fits, seed 20260812) shows that enabling the cutoff
> degrades mechanistic-model recovery from 55.9% to 36.1% and raises
> false-PSO selection on mechanistic data from 0.0% to 2.1%. Because
> MIN_FIT_POINTS = 6 and typical ODS datasets have 7 points, all cutoff
> values below 1.0 produce an identical 6-point retained set — the
> control is effectively binary, not continuous.
>
> On datasets with enough points for the cutoff to act as a genuine
> continuum (more than MIN_FIT_POINTS + 1), users studying pure
> adsorption kinetics with only PFO/PSO in play may lower the slider.
> Note that this remains a last-point proxy, not Simonin's F(t) =
> q(t)/q_e; see Simonin (2016), Chem. Eng. J.,
> DOI 10.1016/j.cej.2016.04.079.
>
> Both critiques of PSO target linearised fitting. Simonin (2016) shows
> that near-equilibrium points align spuriously in a t/q vs t plot and
> inflate PSO's r². Kostoglou & Karapantsios (2022, Colloids Interfaces
> 6, 55, DOI 10.3390/colloids6040055) reach the same conclusion
> independently: the apparent success of the linearised PSO form is
> artificial, arising from overweighting the large-t behaviour of q, and
> can make PSO appear better even than sophisticated mechanistic models.
> Both papers recommend non-linear fitting; CatLab fits non-linearly, so
> neither critique applies.
>
> CatLab also follows Kostoglou & Karapantsios' first recommendation by
> design: it works with removal % (a function of the directly measured
> C/C₀) rather than the calculated adsorbed mass q, avoiding propagation
> of catalyst-mass and volume uncertainty into the fitted data.

### k ± SE and r₀

**Standard Error** from the `curve_fit` covariance matrix: $SE_k = \sqrt{[\Sigma]_{kk}}$

**Initial reaction rate r₀:**

| Model | r₀ formula |
|-------|-----------|
| Zero-order | $r_0 = k_0$ |
| Pseudo-first-order | $r_0 = k_{app} \cdot C_0$ |
| Pseudo-second-order | $r_0 = k_2 \cdot C_0^2$ |
| Elovich | $r_0 = \alpha$ |
| L-H | $r_0 = k_{LH} K C_0 / (1 + K C_0)$ |
| Power-Law | $r_0 = k \cdot C_0^n$ |

---

## Weighted fit with SD (Tab 1)

Supply optional SD columns next to the removal columns, named
`"Cat-A Removal (%)"` and `"Cat-A Removal SD (%)"`; the SD is in removal percentage
points.

- Weights are `1/SD²` and relative (`absolute_sigma=False`), so only the ratios
  between SDs matter.
- AICc uses weighted residuals; R² is unweighted. Do not compare the AICc of a
  weighted fit with that of an unweighted fit.
- Weighting is off by default. A catalyst with a missing or zero SD on a used point
  is fitted unweighted, with a warning.
- Enter SD, not standard error. SDs from 2-3 replicates are themselves very
  uncertain, so report both fits if they differ.
- Only Tab 1 is weighted; fits in the other tabs are unweighted.

---

## ⚗️ TOF / TON (Tab 4)

### Option A — Metal / Metal Oxide Catalysts (site-based)

```
TOF₀ (h⁻¹) = r₀ · V / n_sites (initial rate; independent of the stopping time)
TON = n_substrate_converted / n_active_sites     (dimensionless)
TOF (h⁻¹) = TON / t_reaction     (average TOF)
```

Active site density from direct measurement (TPD/TPR/chemisorption) or BET + material-type presets.

### Option B — Carbon-based / Metal-free Catalysts (mass-normalized)

**r₀/m is the headline value** (initial rate; independent of the stopping time);
**TOF_mass is the average** over the run.

For graphene-like, N/B-doped carbon and similar materials, defining "active sites" is
ambiguous. Mass-normalized TOF is the standard in the ODS literature for metal-free catalysts.

```
TOF_mass (mmol·g⁻¹·min⁻¹) = n_DBT_removed / (m_cat × t_reaction)
TOF_BET  (mmol·m⁻²·min⁻¹) = TOF_mass / BET_area
```

**BET from Excel:** Add a sheet named `Catalyst_Properties` to your data file:

| Catalyst | BET (m²/g) | Notes |
|----------|------------|-------|
| g-SiC | 150 | N₂ adsorption, 77 K |
| g-NSiC | 250 | |

The app reads BET values automatically and pre-fills the input fields.

---

## 🌡️ Arrhenius Analysis (Tab 8)

Upload one kinetic data file per temperature. The app fits each dataset, extracts k(T), then fits:

k(T) = A · exp(−Eₐ / RT)

Reports Eₐ and A with **95% confidence intervals**.

> ⚠️ For L-H and Power-Law models, k is a composite parameter — Eₐ is apparent.
> Use a single fixed model (e.g. Pseudo-second-order) for a valid Arrhenius plot.

---

## 📐 Initial rate vs C0 (L-H)

One file is one initial concentration C0, with the same temperature, catalyst dose and
oxidant conditions in every run. Each removal column is one catalyst, matched by exact
column name across files.

- Replicate rows at the same time are averaged; at least 3 distinct times t > 0 are required.
- r0 is the no-intercept least-squares fit C0 − C(t) = a·t − b·t² over the early points
  (removal ≤ 50 %, minimum 3 points; flagged if the minimum forces a point above 50 %).
- The L-H fit r0 = a·C0 / (1 + K·C0) fits a = k·K and K, unweighted, and needs at least
  3 distinct C0 (6 or more recommended).
- k and K are reported only when the 95 % CI half-width of K is smaller than K and
  K·max(C0) ≥ 1e-3; otherwise only k·K is reported.
- Limitations: a good L-H fit does not prove the mechanism because several mechanisms
  give the same rate law; the CI reflects scatter of r0 only, not the error of estimating
  r0 from early points; use the same temperature, catalyst dose and oxidant concentration
  in every run, with the oxidant in large excess; if the O/S ratio is fixed instead, the
  oxidant concentration changes with C0 and k and K are apparent values for that ratio;
  product inhibition or a late first sample biases r0 low.

Source: Ollis, D. F. (2018), Front. Chem. 6:378, doi 10.3389/fchem.2018.00378.

---

## 📦 Supported Units & Concentration Logic

### ppmS vs ppm — Key Distinction

| Feature | ppmS | ppm / mg/L |
|---|---|---|
| What is measured | Mass of sulfur atom | Mass of the pollutant molecule |
| MW used | MW_S = 32.06 g/mol (auto-applied) | MW of compound (e.g. DBT = 184.26 g/mol) |
| Default definition | mg S / L fuel (volumetric) | mg compound / L solution |

### ppmS Conversion (Volumetric default)

```
C₀ [mol/L] = C [mg S/L] / (MW_S [g/mol] × 10³)
```

**Example:** 250 ppmS → 250 / 32.06 / 1000 = **7.798 × 10⁻³ mol/L**

> **Mass basis (advanced):** For true mass fraction (mg S / kg fuel, e.g. XRF or ASTM D5453),
> switch to Mass basis in the sidebar — fuel density ρ (g/mL) is then applied.

### Full Unit Support

| Unit | Conversion basis | MW Required? |
|---|---|---|
| ppmS | mg S / L fuel → mol/L via MW_S (volumetric default) | ❌ |
| ppm / mg/L | mg compound / L → mol/L via MW_compound | ✅ |
| mmol/L | Direct × 10⁻³ | ❌ |
| mol/L | Direct | ❌ |
| g/L | ÷ MW_compound → mol/L | ✅ |

---

## 🧪 Example: ECODS Experimental Conditions

| Parameter | Value | Unit |
|-----------|-------|------|
| Initial sulfur concentration | 250 | ppmS (mg S / L fuel, volumetric) |
| Model solvent | n-Heptane | ρ = 0.684 g/mL |
| **C₀ (mol/L)** | **7.798 × 10⁻³** | 250 / 32.06 / 1000 |
| O/S molar ratio | 0.5 | 

---

## 📄 Input File Format

**Required columns in `Raw_Data` sheet:**
- `Time (min)` — reaction time
- One or more catalyst columns: `CatName Removal (%)`

Time must be in minutes.

**Optional sheet — `Catalyst_Properties`** (for Tab 4 Option B):
- `Catalyst` — must match catalyst column names
- `BET (m²/g)` — BET surface area

Download the advanced template from Tab 1 to get a pre-filled Excel file.

---

## 🗂 Repository Structure

```
CatLab-Tools/
├── app_ods.py          # Main Streamlit app (v3.8.0)
├── requirements.txt    # numpy, pandas, matplotlib, scipy, openpyxl, streamlit
├── CHANGELOG.md        # Full version history
├── CITATION.cff        # Citation metadata (DOI: 10.5281/zenodo.20753373)
├── catlab/             # Core Python library modules
├── examples/           # Example datasets
├── tests/              # Unit tests
└── .github/            # GitHub Actions / workflows
```

---

## 📚 References

1. Barghi, S.H. et al. *ACS Omega* **2025**, 10, 15947. DOI: [10.1021/acsomega.4c06722](https://doi.org/10.1021/acsomega.4c06722)
2. Dhir, S. et al. *J. Hazard. Mater.* **2009**, 161, 1360. DOI: [10.1016/j.jhazmat.2008.04.099](https://doi.org/10.1016/j.jhazmat.2008.04.099)
3. Sengupta, A. et al. *Ind. Eng. Chem. Res.* **2012**, 51, 147. DOI: [10.1021/ie2024068](https://doi.org/10.1021/ie2024068)
4. Safa, M. et al. *Fuel* **2019**, 239, 24. DOI: [10.1016/j.fuel.2018.10.147](https://doi.org/10.1016/j.fuel.2018.10.147)
5. Burnham, K.P.; Anderson, D.R. *Model Selection and Multimodel Inference*, 2nd ed.; Springer, 2002. *(AICc criterion)*
6. Simonin, J.-P. *Chem. Eng. J.* **2016**, 300, 254. DOI: [10.1016/j.cej.2016.04.079](https://doi.org/10.1016/j.cej.2016.04.079) *(85% fractional-uptake cutoff to reduce artificial PSO dominance in PFO/PSO adsorption studies)*
7. Kostoglou, M.; Karapantsios, T.D. *Colloids Interfaces* **2022**, 6, 55. DOI: [10.3390/colloids6040055](https://doi.org/10.3390/colloids6040055) *(broader critique of pseudo-second-order artifacts — why the cutoff does not transfer to a multi-model portfolio)*
8. Grzesik, M.; Szymonski, K. *Ind. Eng. Chem. Res.* **2021**, 60, 8957. DOI: [10.1021/acs.iecr.1c01663](https://doi.org/10.1021/acs.iecr.1c01663) *(comment on PSO misuse)*
9. Box, G.E.P.; Behnken, D.W. *Technometrics* **1960**, 2, 455–475. *(Box-Behnken designs, Tab 10)*
10. Montgomery, D.C. *Design and Analysis of Experiments*; Wiley. *(central composite designs, lack-of-fit and curvature tests, PRESS, Tab 10)*

---

## 🔗 Related Repositories

| Repo | Purpose |
|------|---------|
| [BET_analyser](https://github.com/Hj1308/BET_analyser) | BET, BJH, T-Plot, isotherm & hysteresis |
| [EISForge](https://github.com/Hj1308/EISforge) | EIS analysis + ML |
| [sem-particle-analyzer](https://github.com/Hj1308/sem-particle-analyzer) | SEM particle sizing |
| [Raman-analysis](https://github.com/Hj1308/Raman-analysis) | Raman spectroscopy toolkit |

---

## Changelog

| Version | Key Changes |
|---------|-------------|
| **v3.8.0** | New model "Pseudo-first (initial drop)" (fast initial step + first order; 9 models); Tab 1 warns when fewer than 6 points; Tab 2 flags linearisation intercepts that contradict the model; CSV uploads work in every tab; end-to-end UI tests, ruff formatting |
| **v3.7.0** | t=0 anchor point no longer counted as data (R², AICc, residual stats); exact L-H solution (Lambert W); Double-Exponential k1 always fast; Eley-Rideal removed (8 models); warning for non-minute time columns; fractional-time exclusion fixed; `pyproject.toml` |
| **v3.6.0** | One model-selection rule (AICc) across package API and app; initial-rate TOF in Tab 4; Tab 2 R² shown as a diagnostic, no ranking; exact reporting of fractional excluded times |
| **v3.5.5** | AICc counts σ² as a parameter (K = p+1); Arrhenius CI uses the t-distribution; MIN_FIT_POINTS = 6; Akaike weights |
| **v3.5.4** | Package kinetics fitting moved from linearised regression to the shared non-linear engine |
| **v3.5.3** | Power-Law n>1 bug fix; Eley-Rideal excluded from auto-selection; Arrhenius composite-k warning; CSV auto-separator; Tab 4 Option B mass-normalized TOF for carbon catalysts |
| **v3.5.2** | Auto-saturation detection (8%/15% thresholds); per-catalyst point exclusion in Tab 1; linearized plots based on best model |
| **v3.5.1** | Power-Law numerical stability; Tab 8 savefig fix; model classification in assumptions |
| **v3.5.0** | ppmS volumetric default (no density); AICc model selection; Pseudo-second-order rename; residual diagnostics ddof fix |
| **v3.4** | Tab 8 Arrhenius multi-temperature; Tab 9 residual diagnostics |
| **v3.3** | L-H t½ analytical fix; centralised data loader; shared file uploader |
| **v3.2** | ppmS/ppm dual C₀ display; solvent selector; oxidant efficiency tab |
| **v3.0** | L-H model; k±SE; r₀; Power-Law; Eley-Rideal; Avrami; Double-Exponential |

> Full changelog: [CHANGELOG.md](./CHANGELOG.md)

---

## Cite This Software

If you use CatLab-Tools in your research, please cite the version you used:

> Jafari, H. (2026). *CatLab-Tools: Oxidative Desulfurization Kinetics & Analysis Suite* (v3.8.0). Zenodo.
> DOI: [10.5281/zenodo.23112259](https://doi.org/10.5281/zenodo.23112259)

| DOI | Resolves to |
|-----|-------------|
| [10.5281/zenodo.23112259](https://doi.org/10.5281/zenodo.23112259) | v3.8.0 only — cite this for results produced with v3.8.0 |
| [10.5281/zenodo.23091566](https://doi.org/10.5281/zenodo.23091566) | v3.7.0 only — cite this for results produced with v3.7.0 |
| [10.5281/zenodo.20753373](https://doi.org/10.5281/zenodo.20753373) | All versions (always the latest release) |

Results from v3.7.0 onward differ slightly from earlier versions (the t=0 point is
no longer counted as data, and L-H uses its exact solution); cite the
version-specific DOI so the numbers can be reproduced.

---

## License

MIT License. See [LICENSE](./LICENSE) for full terms.

Copyright (c) 2026 Hoda Jafari

