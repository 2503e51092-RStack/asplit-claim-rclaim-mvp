#!/usr/bin/env python3
"""
run_audit_suite.py (v0.2.0) — End-to-end verification of ASPLIT + CLAIM + RCLAIM.

Runs:
  1. 20,000-rep Monte Carlo FWER/Power table at composite null boundary p0=0.55,
     explicitly separating 1-split cal FWER vs 2-split (cal ∧ test) FWER & Power,
     with an explicit Corr_50%_Verdict flagging conjunctive FWER breaches (B1, B3, M4).
  2. Red-Team Audit (RT1-RT7, including pre-lock ledger conservation & outcome-blind pruning).
  3. Synthetic 4-Outcome ML Benchmark (default strict_v262 + side-by-side conjunctive comparison)
     + Overhauled RCLAIM Lantern (B4, M3) + Audit Card Export.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from asplit_claim import (
    ml_pair as MP,
    power_gate as PG,
    asplit_gate as AG,
    ml_claim_runner as MCR,
    rclaim_ml as RC,
)


def run_monte_carlo_table(reps: int = 20_000, n_split: int = 250, seed: int = 20261224) -> pd.DataFrame:
    """
    Simulate strictly at the composite null boundary p0 = 0.55 (NOT 0.50).
    Reports BOTH 1-split (cal-only) and 2-split (cal ∧ test) exact analytic bounds & power.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for m in (1, 4, 14):
        for mode in ("strict_v262", "conjunctive"):
            kc = PG.k_crit(n_split, m, mode=mode)
            fwer_1s = PG.analytic_one_split_fwer_bound(n_split, m, mode=mode)
            fwer_2s = PG.analytic_two_split_fwer_bound(n_split, n_split, m, mode=mode)

            # Simulate independent cal & test at composite boundary p0 = 0.55
            k_cal = rng.binomial(n_split, PG.THR, size=(reps, m))
            k_tst = rng.binomial(n_split, PG.THR, size=(reps, m))
            fwer_mc_2s = float(np.any((k_cal >= kc) & (k_tst >= kc), axis=1).mean())
            se = float(np.sqrt(fwer_mc_2s * (1.0 - fwer_mc_2s) / reps))

            # Simulate 50% shared overlap/correlation at boundary p0 = 0.55
            shared = rng.binomial(n_split // 2, PG.THR, size=(reps, m))
            k_cal_c = shared + rng.binomial(n_split // 2, PG.THR, size=(reps, m))
            k_tst_c = shared + rng.binomial(n_split // 2, PG.THR, size=(reps, m))
            fwer_corr = float(np.any((k_cal_c >= kc) & (k_tst_c >= kc), axis=1).mean())

            pwr_1s = PG.exact_one_split_power(n_split, 0.65, m, mode=mode)
            pwr_2s = PG.exact_two_split_power(n_split, n_split, 0.65, m, mode=mode)
            mde_2s = PG.mde_two_split(n_split, n_split, m, mode=mode)

            rows.append({
                "N_split": n_split,
                "m": m,
                "mode": mode,
                "alpha_split": round(PG.per_split_alpha(m, mode=mode), 5),
                "k_crit": kc,
                "FWER_1split_p55": round(fwer_1s, 4),
                "FWER_2split_p55": round(fwer_2s, 4),
                "MC_2split_p55": f"{fwer_mc_2s:.4f} ± {1.96 * se:.4f}",
                "FWER_corr50_p55": round(fwer_corr, 4),
                "Corr50_Verdict": "BREACHES_ALPHA" if fwer_corr > PG.ALPHA else "HOLDS",
                "Pwr1s_0.65": round(pwr_1s, 4),
                "Pwr2s_0.65": round(pwr_2s, 4),
                "MDE2s_80%": mde_2s,
            })
    return pd.DataFrame(rows)


def run_redteam_suite() -> pd.DataFrame:
    rows = []

    # RT1: Clustered entities (25 x 10 = 250, rho=0.5 -> D_eff = 5.5 -> n_eff = 45 < 50)
    d_eff = 1.0 + (10 - 1) * 0.5
    n_eff_rt1 = int(np.floor(250 / d_eff))
    v_rt1 = PG.evaluate_two_split(35, n_eff_rt1, 35, n_eff_rt1, m=4, mode="conjunctive", splits_independent=True)
    rows.append({"Attack": "RT1: Clustered Entities (rho=0.5)", "Metric": f"n_eff={n_eff_rt1} -> {v_rt1.reason}", "Verdict": "HOLDS" if not v_rt1.certified else "BREAKS"})

    # RT2: 98% Tie-Rate Mirage (+0.8% net lift)
    y = np.ones(10_000, dtype=int); a = np.ones(10_000, dtype=int); b = np.ones(10_000, dtype=int)
    b[:140] = 0; a[140:200] = 0
    ps = MP.extract_discordant_wins(y, a, b, task="classification")
    v_rt2 = PG.evaluate_two_split(
        ps.k_eff, ps.n_eff, ps.k_eff, ps.n_eff, m=4, mode="conjunctive", splits_independent=True,
        cal_tie_rate=ps.tie_rate, test_tie_rate=ps.tie_rate, cal_net_lift=ps.net_lift, test_net_lift=ps.net_lift,
    )
    rows.append({"Attack": "RT2: 98% Tie-Rate Mirage", "Metric": f"tie={ps.tie_rate:.0%}, lift={ps.net_lift:+.3%} -> {v_rt2.reason}", "Verdict": "HOLDS" if not v_rt2.certified else "BREAKS"})

    # RT3: Disjoint Entities + Overlapping Time Window
    indep, why = MP.check_split_independence({"e1", "e2"}, {"e3", "e4"}, cal_times=[1, 2, 5], test_times=[3, 4, 6])
    v_rt3 = PG.evaluate_two_split(155, 250, 155, 250, m=14, mode="conjunctive", splits_independent=indep)
    rows.append({"Attack": "RT3: Disjoint Entities + Shared Regime", "Metric": f"indep={indep} ({why}) -> mode={v_rt3.mode_used}", "Verdict": "HOLDS" if (v_rt3.mode_used == "strict_v262" and not v_rt3.certified) else "BREAKS"})

    # RT4: Heavy-Tailed Entity Dominance (1 user = 60% rows)
    ent_ids = ["power_user"] * 150 + [f"u_{i}" for i in range(100)]
    ps_ht = MP.extract_discordant_wins(np.ones(250), np.array([1]*170 + [0]*80), np.zeros(250), entity_ids=ent_ids)
    rows.append({"Attack": "RT4: Heavy-Tailed Entity Dominance", "Metric": f"n_eff={ps_ht.n_eff} (d_eff={ps_ht.d_eff})", "Verdict": "HOLDS" if ps_ht.n_eff <= 3 else "BREAKS"})

    # RT5: Strawman 0% Baseline Detection
    df_s = pd.DataFrame({
        "row_id": [f"r{i}" for i in range(200)],
        "time": np.arange(200),
        "entity": [f"e{i}" for i in range(200)],
        "y_true": np.ones(200, dtype=int),
        "baseline": np.zeros(200, dtype=int),
        "H_coin": np.array([1, 0] * 100),
    })
    v_df, _ = MCR.run_ml_claim_audit(
        splits={"cal": df_s.iloc[:100].copy(), "test": df_s.iloc[100:].copy()},
        hypotheses={"H_coin": "H_coin"}, id_col="row_id", y_col="y_true", baseline_col="baseline",
        ledger=MCR.SplitLedger(), requested_mode="strict_v262", time_col="time", entity_col="entity",
        data_label="SYNTHETIC_RT5",
    )
    flag = v_df.loc[0, "baseline_flag"]
    rows.append({"Attack": "RT5: Strawman 0% Baseline", "Metric": f"baseline_flag={flag}", "Verdict": "HOLDS" if flag == "WARN_STRAWMAN_BASELINE" else "BREAKS"})

    # RT6: Full Outcome-Blind Pre-Lock Planning (drops y_true from cal, test, AND ood!)
    sample = pd.read_csv(REPO_ROOT / "data" / "sample_ml_predictions.csv")
    cal_no_y = sample[sample["split"] == "cal"].drop(columns=["y_true"]).copy()
    test_no_y = sample[sample["split"] == "test"].drop(columns=["y_true"]).copy()
    ood_no_y = sample[sample["split"] == "ood"].drop(columns=["y_true"]).copy()
    plans = AG.plan_hypotheses(
        splits={"cal": cal_no_y, "test": test_no_y, "ood": ood_no_y},
        hypotheses={"H1_strong": "H1_strong", "H3_sparse_ties": "H3_sparse_ties"},
        baseline_col="baseline", requested_mode="strict_v262", time_col="time", entity_col="entity",
    )
    by_id = {p.hypothesis_id: p for p in plans}
    ok_rt6 = (by_id["H1_strong"].route == "FEASIBLE_ID_OOD" and by_id["H3_sparse_ties"].route == "PRUNED_UNDERPOWERED" and by_id["H1_strong"].m_eff_family == 1)
    rows.append({"Attack": "RT6: Full Outcome-Blind Planning (P1/P2/P5)", "Metric": f"Zero y_true on cal/test/ood -> m_eff={by_id['H1_strong'].m_eff_family}/2", "Verdict": "HOLDS" if ok_rt6 else "BREAKS"})

    # RT7: Pre-Lock Abort Conserves SplitLedger when all hypotheses are underpowered
    ledger_rt7 = MCR.SplitLedger()
    _, rec_rt7 = MCR.run_ml_claim_audit(
        splits={s: sample[sample["split"] == s].reset_index(drop=True) for s in ("cal", "test", "ood")},
        hypotheses={"H3_sparse_ties": "H3_sparse_ties"}, id_col="row_id", y_col="y_true", baseline_col="baseline",
        ledger=ledger_rt7, requested_mode="strict_v262", time_col="time", entity_col="entity",
        data_label="SYNTHETIC_RT7",
    )
    ok_rt7 = (rec_rt7["ledger_locked"] is False and rec_rt7["aborted_pre_lock"] is True and len(ledger_rt7._committed_hashes) == 0)
    rows.append({"Attack": "RT7: Pre-Lock Abort Conserves Ledger", "Metric": f"ledger_locked={rec_rt7['ledger_locked']}, hashes={len(ledger_rt7._committed_hashes)}", "Verdict": "HOLDS" if ok_rt7 else "BREAKS"})

    return pd.DataFrame(rows)


def main():
    print("=== 1. MONTE CARLO FWER & POWER AUDIT AT BOUNDARY p0=0.55 (20,000 reps, N=250/split) ===")
    print(run_monte_carlo_table().to_string(index=False))

    print("\n=== 2. RED-TEAM SUITE (RT1-RT7) ===")
    rt_df = run_redteam_suite()
    print(rt_df.to_string(index=False))
    assert (rt_df["Verdict"] == "HOLDS").all(), "Red-team breach detected!"

    print("\n=== 3. SYNTHETIC 4-OUTCOME ML DEMO (DEFAULT strict_v262) + RCLAIM LANTERN ===")
    df = pd.read_csv(REPO_ROOT / "data" / "sample_ml_predictions.csv")
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("cal", "test", "ood")}
    hyps = {c: c for c in ("H1_strong", "H2_null", "H3_sparse_ties", "H4_ood_collapse")}
    verdicts_df, receipt = MCR.run_ml_claim_audit(
        splits=splits, hypotheses=hyps, id_col="row_id", y_col="y_true", baseline_col="baseline",
        ledger=MCR.SplitLedger(), requested_mode="strict_v262", time_col="time", entity_col="entity",
        data_label="SYNTHETIC_DEMO_FIXTURE",
    )
    rclaim_df = RC.diagnose_family(verdicts_df, m_eff=receipt["m_eff"])
    paths = MCR.export_audit_card(verdicts_df, receipt, out_dir=REPO_ROOT / "audit_outputs", rclaim_df=rclaim_df)
    print("Receipt (strict_v262 default):", receipt)
    print(verdicts_df[["hypothesis", "m_eff", "k_cal", "n_eff_cal", "cal_lcb", "k_test", "n_eff_test", "test_lcb", "ood_lcb", "ood_status", "verdict"]].to_string(index=False))
    print("\nRCLAIM Lantern (v0.2.0 — claim_emitted strictly False):")
    print(rclaim_df[["hypothesis", "lantern_rank", "diagnosis", "test_ucb", "n_req_claim_per_split", "n_req_null_expected", "n_req_null_80", "n_req_raw_floor", "claim_emitted"]].to_string(index=False))
    for _, r in rclaim_df.iterrows():
        print(f"  [{r['hypothesis']}] {r['action_note']}")
    print("\nExported:", paths)


if __name__ == "__main__":
    main()
