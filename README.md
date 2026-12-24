# ASPLIT + CLAIM + RCLAIM — ML Hypothesis Gate (`v0.2.0`)
[![DOI](https://zenodo.org/badge/github/1510503713.svg)](https://doi.org/10.5281/zenodo.25611813)
A statistically pure, zero-shadowing hypothesis-testing repository for tabular, temporal, and grouped ML evaluation (`text_guardrails=False`). Runs cleanly in **Google Colab**, **Kaggle Notebooks** (including offline mode), or locally.

> **Scope Notice:** This repository audits **pre-split** ML prediction CSVs (`cal`, `test`, optional `ood`). Full ASPLIT data-carve/buffer materialization is separate. The bundled `data/sample_ml_predictions.csv` is a **SYNTHETIC DEMO FIXTURE** built to exercise all 4 gate branches and is not an empirical ML benchmark.

## Pipeline Order (`v0.2.0` Pre-Lock Pruning)

1. **Outcome-Blind Pre-Lock Power Gate (`asplit_gate.py`)**
   - Never accesses `y_true` on `cal`, `test`, or `ood`.
   - For binary classification, `pred_model != pred_baseline` gives exact, outcome-blind discordant capacity (and Kish unequal-weight $n_{\text{eff}}$ + ICC deflation).
   - Routes every hypothesis to `FEASIBLE_ID_OOD`, `IN_DOMAIN_ONLY`, or `PRUNED_UNDERPOWERED`.
   - Excludes `PRUNED_UNDERPOWERED` variants **before** locking `SplitLedger` so dead runs never burn splits and surviving multiplicity is valid $m_{\text{eff}} = |H_{\text{surviving}}|$.
2. **CLAIM Lock Arm (`ml_pair.py`, `power_gate.py`, `ml_claim_runner.py`)**
   - **Default Safe Mode:** `strict_v262` ($\alpha / m_{\text{eff}}$ per split).
   - **Experimental Mode:** `conjunctive` ($\sqrt{\alpha / m_{\text{eff}}}$ per split), gated behind zero entity overlap + temporal/domain separation and stamped with a `CONJUNCTIVE_FWER_RISK` receipt note because cross-split correlation ($\rho = 0.5$) inflates FWER above $\alpha$.
   - **Hand-Checkable Audit Card:** Exports `k_cal`, `n_eff_cal`, `cal_p`, `cal_lcb`, `k_test`, `n_eff_test`, `test_p`, `test_lcb`, `k_ood`, `n_eff_ood`, `ood_lcb`, `ood_status`, and `alpha_split`.
3. **RCLAIM Lantern Arm (`rclaim_ml.py`)**
   - Strictly forbids `claim_emitted = True` (runtime assertion on every call).
   - `OOD_SHIFT`: returns `n_req_claim_per_split = None` + redesign note when $\hat{p}_{\text{ood}} \le 0.55$.
   - `STAT_NULL`: computes exact Clopper–Pearson `n_req_null_expected` and `n_req_null_80` for publishing equivalence nulls ($\text{CP}_{\text{upper}} < 0.55 - \delta$).
   - `UNDERPOWERED`: computes actionable `n_req_raw_floor` (raw rows/split needed to reach $n_{\text{eff}} \ge 50$).

## Quickstart (Colab / Kaggle)

```python
!unzip -q -o asplit-claim-mvp-v0.2.0.zip
!PYTHONPATH=asplit-claim-mvp-v0.2.0/src python -m unittest discover -s asplit-claim-mvp-v0.2.0/tests -v
!python asplit-claim-mvp-v0.2.0/scripts/run_audit_suite.py
```
| Hypothesis | Model vs. LogReg(C=1) | cal k/n_eff (p) | test k/n_eff (net lift) | ood k/n_eff (LCB) | Δ Acc (test / ood) | Verdict (`strict_v262`, m_eff=4) | RCLAIM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `H1_hgb` | HistGradientBoosting(d=6) | 292/378 (0.000000) | 301/414 (+6.63%) | 733/2672 (0.2551) | +6.63 / -13.94 pp | `IN_DOMAIN_ONLY` | #1 `OOD_SHIFT` |
| `H2_rf` | RandomForest(150, d=14) | 248/336 (0.000000) | 264/374 (+5.43%) | 830/2617 (0.2968) | +5.43 / -11.07 pp | `IN_DOMAIN_ONLY` | #2 `OOD_SHIFT` |
| `H3_dt14` | DecisionTree(d=14) | 288/544 (0.843345) | 295/560 (+1.06%) | N/E | +1.06 / -7.02 pp | `REJECTED_CAL` | #3 `STAT_NULL` |
| `H4_dt3` | DecisionTree(d=3) | 220/539 (1.000000) | 234/538 (-2.47%) | N/E | -2.47 / -2.63 pp | `BLOCKED_TIE_MIRAGE` | #4 `TIE_MIRAGE` |
| `H5_logreg_c05` | LogReg(C=0.5) | N/E (n_eff=1) | N/E (n_eff=1) | N/E (n_eff=6) | -0.04 / -0.07 pp | `PRUNED_PRE_LOCK` | #5 `UNDERPOWERED` |

<!-- REAL_BENCHMARKS_AND_PLOTS_START -->
### Cross-Benchmark Summary (`strict_v262`, vs. `LogisticRegression(C=1.0)`)

| Dataset | Regime & Split | `H1_hgb` Δ Acc (test / ood) | `H1_hgb` Verdict (RCLAIM) | `m_eff` (`alpha_split`) |
| --- | --- | --- | --- | --- |
| California Housing (`n=20,000`) | Spatial OOD (`lat < 35.5°` vs. `≥ 35.5°`) | +6.63 / **-13.94 pp** | `IN_DOMAIN_ONLY` (`OOD_SHIFT`) | 4 (`0.0125`) |
| Adult Census (`n=46,043`) | Non-spatial OOD (`Private` vs. non-`Private`, +11.2 pp shift) | +1.33 / **+2.98 pp** | `CONFIRMED_CROSS_DOMAIN` (`PASS_LOCK`) | 4 (`0.0125`) |
| Electricity `ELEC2` (`n=45,120`) | Grouped + Temporal (day clusters, 1-day purge, `icc_est=0.2579`*) | +1.29 / -0.55 pp | `PRUNED_PRE_LOCK` (`n_eff_cal=44`) | 1 (`0.0500`) |

### Real-World Benchmark Plots

#### 1. In-Domain Gains vs. Out-of-Distribution Reality
![In-Domain vs OOD Accuracy Delta](figures/fig1_test_vs_ood_accuracy_delta.png)
*`H1_hgb` swings from **-13.94 pp** under spatial coordinate shift (California Housing) to **+2.98 pp** cross-domain certified without coordinates (Adult Census), and drops to **-0.55 pp** on future days (`ELEC2`, pruned pre-lock).*

#### 2. Exact Discordant Win Rates & Clopper–Pearson Bounds (`p0 = 0.55`)
![Exact Binomial Win Rates and Clopper-Pearson Bounds](figures/fig2_discordant_win_rates_ci.png)
*Only Adult `H1_hgb` keeps all three splits (`cal`, `test`, `ood`) strictly above `p0 = 0.55` at `alpha_split = 0.0125`.*

#### 3. `ELEC2` Cluster Deflation & `_cluster_effective_n()` ICC Invariance
![ELEC2 Cluster Deflation and ICC Invariance](figures/fig3_elec2_cluster_deflation.png)
*Day-clustering cuts `cal` discordant capacity by 6.3×–10.1× (Panel A). Panel B illustrates why `v0.2.0`'s `min(n_disc, kish_n_eff, icc_n_eff)` reduces to worst-case `kish_n_eff` (`ICC = 1.0`) for all `icc ∈ [0, 1]`.*

#### 4. Overclaim `TIE_MIRAGE` Guard Boundary (`test` split)
![Overclaim Tie-Mirage Guard Boundary](figures/fig4_tie_mirage_guard.png)
*All 9 evaluated hypotheses across the `tie > 80% AND net lift < +1.0 pp` guard zone; boxed `[null]` points show `published_null = True`.*

### Adult Census Full Breakdown (`REAL_ADULT_WORKCLASS_OOD`, `m_eff=4`)

| Hypothesis | Model vs. LogReg(C=1) | cal k/n_eff (p) | test k/n_eff (net lift) | ood k/n_eff (LCB) | Δ Acc (test / ood) | Verdict | RCLAIM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `H1_hgb` | HistGradientBoosting(d=6) | 259/389 (0.000002) | 261/409 (+1.33%) | 688/1015 (0.6439) | +1.33 / +2.98 pp | `CONFIRMED_CROSS_DOMAIN` | #1 `PASS_LOCK` |
| `H2_rf` | RandomForest(150, d=14) | 198/348 (0.255857) | 224/373 (+0.88%) | N/E | +0.88 / +1.61 pp | `BLOCKED_TIE_MIRAGE` | #2 `TIE_MIRAGE` |
| `H3_dt12` | DecisionTree(d=12) | 261/520 (0.987561) | 276/576 (-0.28%) | N/E | -0.29 / -0.06 pp | `BLOCKED_TIE_MIRAGE` | #3 `TIE_MIRAGE` |
| `H4_dt3` | DecisionTree(d=3) | 225/504 (0.999999) | 233/532 (-0.78%) | N/E | -0.78 / -0.07 pp | `BLOCKED_TIE_MIRAGE` | #4 `TIE_MIRAGE` |
| `H5_logreg_c95` | LogReg(C=0.95) | N/E (n_eff=6) | N/E (n_eff=6) | N/E (n_eff=18) | 0.00 / +0.04 pp | `PRUNED_PRE_LOCK` | #5 `UNDERPOWERED` |

### Electricity `ELEC2` Full Breakdown (`REAL_ELEC2_GROUPED_TIME`, `m_eff=1`, `icc_est=0.2579`*)

| Hypothesis | Model vs. LogReg(C=1) | cal k/n_eff (p) | test k/n_eff (net lift) | ood | Δ Acc (test / ood) | Verdict | RCLAIM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `H3_dt10` | DecisionTree(d=10) | 36/57 (0.13431) | 29/56 (+0.55%) | N/E | +0.54 / -5.66 pp | `BLOCKED_TIE_MIRAGE` | #1 `TIE_MIRAGE` |
| `H1_hgb` | HistGradientBoosting(d=6) | N/E (n_eff=44) | N/E (n_eff=49) | N/E (n_eff=95) | +1.29 / -0.55 pp | `PRUNED_PRE_LOCK` | #2 `UNDERPOWERED` |
| `H2_rf` | RandomForest(150, d=14) | N/E (n_eff=42) | N/E (n_eff=47) | N/E (n_eff=116) | +0.73 / -0.65 pp | `PRUNED_PRE_LOCK` | #3 `UNDERPOWERED` |
| `H4_dt3` | DecisionTree(d=3) | N/E (n_eff=27) | N/E (n_eff=32) | N/E (n_eff=121) | -0.36 / +1.26 pp | `PRUNED_PRE_LOCK` | #4 `UNDERPOWERED` |
| `H5_logreg_c95` | LogReg(C=0.95) | N/E (n_eff=0) | N/E (n_eff=1) | N/E (n_eff=0) | -0.02 / 0.00 pp | `PRUNED_PRE_LOCK` | #5 `UNDERPOWERED` |

### Known `v0.2.0` Findings Surfaced by Real-World Audits

* **`_cluster_effective_n()` ICC invariance:** `min(n_disc, kish_n_eff, icc_n_eff)` always resolves to worst-case `kish_n_eff` (`ICC = 1.0`) for all `icc ∈ [0, 1]` by Cauchy–Schwarz, leaving `icc_used` purely informational on `ELEC2`.
* **`n_req_raw_floor` rounding:** Rounding `non_tie_rate` to 4 decimals before dividing shifts floor estimates (`125,000` vs. exact `141,850` on CA `H5`; `71,429` vs. `70,634` on Adult `H5`; `+5` to `+24` rows on `ELEC2`).
* **`TIE_MIRAGE` + `published_null = True` on inferior models:** `CA H4_dt3` (`test_ucb = 0.4841`) and `AD H4_dt3` (`test_ucb = 0.4874`) sit strictly below `0.50` yet still emit `published_null = True`.
* **`ood_status` `shift` reference:** Reported `shift` measures `|wr_cal - wr_ood|` (e.g., `0.498` on CA `H1_hgb`), rather than `|wr_test - wr_ood|` (`0.453`).
<!-- REAL_BENCHMARKS_AND_PLOTS_END -->
