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
