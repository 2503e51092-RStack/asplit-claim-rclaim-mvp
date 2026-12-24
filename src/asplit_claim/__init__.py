"""ASPLIT + CLAIM + RCLAIM (v0.2.0): Statistically Pure ML Hypothesis Gate (text_guardrails=False)."""

__version__ = "0.2.0"

from .ml_pair import (
    PairSummary,
    extract_discordant_wins,
    estimate_cluster_icc,
    label_free_discordant_capacity,
    check_split_independence,
)
from .power_gate import (
    THR,
    ALPHA,
    MIN_CLEAN_N,
    MAX_TIE_RATE,
    MIN_NET_LIFT,
    Mode,
    GateVerdict,
    per_split_alpha,
    exact_binom_pval,
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    k_crit,
    analytic_one_split_fwer_bound,
    analytic_two_split_fwer_bound,
    exact_one_split_power,
    exact_two_split_power,
    mde_two_split,
    solve_equivalence_null_n,
    evaluate_two_split,
)
from .asplit_gate import HypothesisPlan, detect_tse_pattern, plan_hypotheses
from .ml_claim_runner import SplitLedger, run_ml_claim_audit, export_audit_card
from .rclaim_ml import LanternDiagnostic, diagnose_family

__all__ = [
    "__version__",
    "PairSummary",
    "extract_discordant_wins",
    "estimate_cluster_icc",
    "label_free_discordant_capacity",
    "check_split_independence",
    "THR",
    "ALPHA",
    "MIN_CLEAN_N",
    "MAX_TIE_RATE",
    "MIN_NET_LIFT",
    "Mode",
    "GateVerdict",
    "per_split_alpha",
    "exact_binom_pval",
    "clopper_pearson_lcb",
    "clopper_pearson_ucb",
    "k_crit",
    "analytic_one_split_fwer_bound",
    "analytic_two_split_fwer_bound",
    "exact_one_split_power",
    "exact_two_split_power",
    "mde_two_split",
    "solve_equivalence_null_n",
    "evaluate_two_split",
    "HypothesisPlan",
    "detect_tse_pattern",
    "plan_hypotheses",
    "SplitLedger",
    "run_ml_claim_audit",
    "export_audit_card",
    "LanternDiagnostic",
    "diagnose_family",
]
