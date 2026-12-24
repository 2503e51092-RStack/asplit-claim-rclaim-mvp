"""Unified invariant + exact arithmetic + randomized property test suite (pytest & unittest compatible)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

from asplit_claim import (
    ml_pair as MP,
    power_gate as PG,
    asplit_gate as AG,
    ml_claim_runner as MCR,
    rclaim_ml as RC,
)

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_ml_predictions.csv"


class TestAsplitClaimV020(unittest.TestCase):
    def test_b1_integer_only_binomial(self):
        with self.assertRaises(TypeError):
            PG.exact_binom_pval(150.5, 250, 0.55)
        with self.assertRaises(TypeError):
            PG.clopper_pearson_lcb(150.5, 250, 0.05)

    def test_exact_fwer_bounds_1split_and_2split_plus_mc(self):
        """Strengthened B1 test: checks 1-split tight bound in [0.5*alpha, alpha], 2-split <= alpha, and MC agreement."""
        rng = np.random.default_rng(12345)
        for m in (1, 4, 14):
            # 1-split strict_v262 at n=250 must be tight in [0.5*alpha, alpha]
            b1 = PG.analytic_one_split_fwer_bound(250, m=m, mode="strict_v262")
            self.assertLessEqual(b1, PG.ALPHA + 1e-12)
            self.assertGreaterEqual(b1, 0.5 * PG.ALPHA)

            # 2-split conjunctive at n=250 must also be tight in [0.5*alpha, alpha]
            b2_conj = PG.analytic_two_split_fwer_bound(250, 250, m=m, mode="conjunctive")
            self.assertLessEqual(b2_conj, PG.ALPHA + 1e-12)
            self.assertGreaterEqual(b2_conj, 0.5 * PG.ALPHA)

            # 2-split strict_v262 <= alpha and matches exact (p_1split^2 * m)
            kc = PG.k_crit(250, m=m, mode="strict_v262")
            p_exact = float(binom.sf(kc - 1, 250, 0.55))
            b2_strict = PG.analytic_two_split_fwer_bound(250, 250, m=m, mode="strict_v262")
            self.assertAlmostEqual(b2_strict, m * (p_exact ** 2), places=10)

        # Seeded MC boundary check at p0=0.55 for conjunctive m=4
        kc4 = PG.k_crit(250, m=4, mode="conjunctive")
        reps = 15_000
        fwer_mc = float(
            np.any(
                (rng.binomial(250, 0.55, size=(reps, 4)) >= kc4)
                & (rng.binomial(250, 0.55, size=(reps, 4)) >= kc4),
                axis=1,
            ).mean()
        )
        b2_c4 = PG.analytic_two_split_fwer_bound(250, 250, m=4, mode="conjunctive")
        self.assertLess(abs(fwer_mc - b2_c4), 0.008)

    def test_discordant_wins_classification_and_regression(self):
        res_c = MP.extract_discordant_wins([1, 0, 1, 0, 1], [1, 0, 1, 1, 0], [0, 0, 0, 0, 0], task="classification")
        self.assertEqual((res_c.n_total, res_c.n_ties, res_c.n_discordant, res_c.k_raw), (5, 2, 3, 2))
        self.assertEqual(res_c.wins.tolist(), [1, 1, 0])

        res_r = MP.extract_discordant_wins([10.0, 10.0, 10.0], [9.5, 10.0, 12.0], [8.0, 10.0, 11.0], task="regression")
        self.assertEqual((res_r.n_ties, res_r.n_discordant, res_r.k_raw), (1, 2, 1))

    def test_icc_estimator_detects_clustered_signal(self):
        # 20 clusters x 10 identical values per cluster -> ICC should be ~1.0
        ents = np.repeat([f"g{i}" for i in range(20)], 10)
        vals = np.repeat(np.arange(20, dtype=float), 10)
        self.assertGreater(MP.estimate_cluster_icc(vals, ents), 0.99)
        # 1 row per entity -> ICC = 0.0
        self.assertEqual(MP.estimate_cluster_icc(np.arange(50), [f"u{i}" for i in range(50)]), 0.0)

    def test_rt1_and_rt4_kish_deflation_property(self):
        """Property test across 50 random heavy-tailed cluster allocations."""
        rng = np.random.default_rng(99)
        for _ in range(50):
            counts = rng.integers(1, 40, size=15)
            ents = np.concatenate([[f"e{i}"] * int(c) for i, c in enumerate(counts)])
            n = len(ents)
            ps = MP.extract_discordant_wins(np.ones(n), np.ones(n), np.zeros(n), entity_ids=ents, icc=0.2)
            self.assertLessEqual(ps.n_eff, min(n, len(counts)))
            self.assertGreaterEqual(ps.d_eff, 1.0)

    def test_rt2_tie_rate_mirage_blocked(self):
        y = np.ones(10_000, dtype=int); a = np.ones(10_000, dtype=int); b = np.ones(10_000, dtype=int)
        b[:140] = 0; a[140:200] = 0
        ps = MP.extract_discordant_wins(y, a, b)
        v = PG.evaluate_two_split(
            ps.k_eff, ps.n_eff, ps.k_eff, ps.n_eff, m=4,
            mode="conjunctive", splits_independent=True,
            cal_tie_rate=ps.tie_rate, test_tie_rate=ps.tie_rate,
            cal_net_lift=ps.net_lift, test_net_lift=ps.net_lift,
        )
        self.assertFalse(v.certified)
        self.assertIn("BLOCKED_TIE_MIRAGE", v.reason)

    def test_rt3_interlock_requires_entity_and_time_separation(self):
        self.assertFalse(MP.check_split_independence({"a", "b"}, {"b", "c"}, cal_times=[1, 2], test_times=[3, 4])[0])
        self.assertFalse(MP.check_split_independence({"a", "b"}, {"c", "d"}, cal_times=[1, 5], test_times=[3, 6])[0])
        self.assertTrue(MP.check_split_independence({"a", "b"}, {"c", "d"}, cal_times=[1, 2], test_times=[3, 4])[0])

    def test_rt6_full_outcome_blind_planning_and_exact_binary_projection(self):
        """plan_hypotheses must work with y_true completely stripped from cal, test, AND ood."""
        df = pd.read_csv(DATA_CSV)
        cal_full = df[df["split"] == "cal"].reset_index(drop=True)
        tst_full = df[df["split"] == "test"].reset_index(drop=True)
        ood_full = df[df["split"] == "ood"].reset_index(drop=True)

        plans = AG.plan_hypotheses(
            splits={
                "cal": cal_full.drop(columns=["y_true"]),
                "test": tst_full.drop(columns=["y_true"]),
                "ood": ood_full.drop(columns=["y_true"]),
            },
            hypotheses={"H1_strong": "H1_strong", "H3_sparse_ties": "H3_sparse_ties", "H4_ood_collapse": "H4_ood_collapse"},
            baseline_col="baseline", requested_mode="strict_v262", time_col="time", entity_col="entity",
        )
        by_id = {p.hypothesis_id: p for p in plans}
        self.assertEqual(by_id["H3_sparse_ties"].route, "PRUNED_UNDERPOWERED")
        self.assertEqual(by_id["H1_strong"].m_eff_family, 2)

        # M2 check: outcome-blind binary disagreement matches actual discordant n_eff EXACTLY!
        ps_h4_ood = MP.extract_discordant_wins(ood_full["y_true"], ood_full["H4_ood_collapse"], ood_full["baseline"], entity_ids=ood_full["entity"])
        self.assertEqual(by_id["H4_ood_collapse"].proj_n_eff_ood, ps_h4_ood.n_eff)

    def test_rt7_pre_lock_abort_and_ledger_determinism(self):
        df = pd.read_csv(DATA_CSV)
        splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("cal", "test", "ood")}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.json"
            ledger = MCR.SplitLedger(ledger_path=p)
            # All-pruned run must NOT lock or write ledger
            _, rec = MCR.run_ml_claim_audit(
                splits=splits, hypotheses={"H3_sparse_ties": "H3_sparse_ties"},
                id_col="row_id", y_col="y_true", baseline_col="baseline",
                ledger=ledger, requested_mode="strict_v262",
            )
            self.assertFalse(rec["ledger_locked"])
            self.assertFalse(p.exists())

            # Permutation-invariant hash determinism + replay/rotation blocking
            l1 = MCR.SplitLedger(ledger_path=p)
            r1 = l1.lock_splits(["c2", "c1"], ["t2", "t1"])
            l2 = MCR.SplitLedger(ledger_path=p)
            with self.assertRaisesRegex(ValueError, "replay"):
                l2.lock_splits(["c1", "c2"], ["t1", "t2"])
            with self.assertRaisesRegex(ValueError, "Role rotation"):
                l2.lock_splits(["t1", "c9"], ["t8", "t9"])
            self.assertEqual(r1["cal_sha256"], MCR.SplitLedger._hash_items(["c1", "c2"])[:16])

    def test_b4_and_m3_rclaim_n_req_and_monotonicity(self):
        """Verify H4 OOD_SHIFT -> None + redesign note, H2 STAT_NULL -> n_req_null_80, H3 -> raw floor."""
        df = pd.read_csv(DATA_CSV)
        splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("cal", "test", "ood")}
        hyps = {c: c for c in ("H1_strong", "H2_null", "H3_sparse_ties", "H4_ood_collapse")}
        verdicts_df, receipt = MCR.run_ml_claim_audit(
            splits=splits, hypotheses=hyps, id_col="row_id", y_col="y_true", baseline_col="baseline",
            ledger=MCR.SplitLedger(), requested_mode="strict_v262", time_col="time", entity_col="entity",
        )
        # m_eff must be 3 (H3 pruned pre-lock!)
        self.assertEqual(receipt["m_eff"], 3)
        self.assertEqual(receipt["m_submitted"], 4)

        vmap = verdicts_df.set_index("hypothesis")
        self.assertTrue(bool(vmap.loc["H1_strong", "cross_domain_certified"]))
        self.assertFalse(bool(vmap.loc["H2_null", "in_domain_certified"]))
        self.assertIn("NOT_EVALUATED", str(vmap.loc["H2_null", "ood_status"]))
        self.assertIn("PRUNED_PRE_LOCK", str(vmap.loc["H3_sparse_ties", "verdict"]))
        self.assertTrue(bool(vmap.loc["H4_ood_collapse", "in_domain_certified"]))
        self.assertFalse(bool(vmap.loc["H4_ood_collapse", "cross_domain_certified"]))

        rclaim_df = RC.diagnose_family(verdicts_df, m_eff=receipt["m_eff"])
        self.assertFalse(bool(rclaim_df["claim_emitted"].any()))
        rmap = rclaim_df.set_index("hypothesis")

        # B4: H4 OOD_SHIFT (ood_win_rate=0.4458 <= 0.55) MUST NOT return 50.0 -> must be NaN/None with redesign note
        self.assertTrue(pd.isna(rmap.loc["H4_ood_collapse", "n_req_claim_per_split"]))
        self.assertIn("no finite n", str(rmap.loc["H4_ood_collapse", "action_note"]).lower())

        # B4/M3: H2 STAT_NULL must compute exact n_req_null_80 > n_req_null_expected
        n_exp = float(rmap.loc["H2_null", "n_req_null_expected"])
        n_p80 = float(rmap.loc["H2_null", "n_req_null_80"])
        self.assertGreater(n_p80, n_exp)
        self.assertGreater(n_exp, 100)

        # B4: H3 UNDERPOWERED must compute actionable raw row target > 500
        self.assertGreater(float(rmap.loc["H3_sparse_ties", "n_req_raw_floor"]), 500)

        # Property check: equivalence n_req_null_80 strictly increases as margin delta widens (target drops)
        _, n_d01 = PG.solve_equivalence_null_n(0.45, alpha_adj=0.05 / 3, eq_margin=0.01)
        _, n_d03 = PG.solve_equivalence_null_n(0.45, alpha_adj=0.05 / 3, eq_margin=0.03)
        self.assertLess(n_d01, n_d03)

    def test_pattern_tse_tracks_dropped_axes(self):
        df = pd.read_csv(DATA_CSV)
        cal, tst, ood = (df[df["split"] == s] for s in ("cal", "test", "ood"))
        self.assertEqual(AG.detect_tse_pattern(cal, tst, ood, time_col="time", entity_col="entity"), "101")
        self.assertEqual(AG.detect_tse_pattern(cal, tst, ood, time_col="time", entity_col=None), "100")
        self.assertEqual(AG.detect_tse_pattern(cal, tst, ood, time_col=None, entity_col=None), "000")


if __name__ == "__main__":
    unittest.main(verbosity=2)
