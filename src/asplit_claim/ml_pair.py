"""
ml_pair.py (v0.2.0) — Statistically pure ML pairing (text_guardrails=False).

Hardened guarantees:
  - Exact integer discordant wins (McNemar-aligned for classification; MAE-aligned for regression).
  - Outcome-blind discordant capacity estimation for pre-lock pruning (exact for binary tasks).
  - One-way ANOVA ICC estimator for repeated-entity clusters (M5).
  - RT1 & RT4: Conservative effective sample size n_eff = min(n_disc, kish_n_eff, icc_n_eff)
    using Kish unequal-weight formula (sum c_g)^2 / sum(c_g^2).
  - RT2: Computes tie_rate and net_lift = (2*k_raw - n_disc) / n_total.
  - RT3: Split independence requires BOTH zero entity overlap AND temporal/domain separation
    before unlocking conjunctive sqrt(alpha/m).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Set, Tuple
import numpy as np


@dataclass(frozen=True)
class PairSummary:
    wins: np.ndarray          # binary {0, 1} on discordant pairs only
    n_total: int              # raw input rows
    n_ties: int               # dropped ties
    tie_rate: float           # n_ties / n_total
    n_discordant: int         # raw discordant count
    k_raw: int                # raw discordant wins
    net_lift: float           # (k_raw - (n_disc - k_raw)) / n_total
    n_eff: int                # conservative effective n (min of ICC & Kish)
    k_eff: int                # deflated integer wins: floor(k_raw / d_eff)
    d_eff: float              # effective design effect (>= 1.0)
    entities: Set[str]        # unique entity IDs present in discordant pairs


def _cluster_effective_n(
    n_disc: int,
    entity_ids_disc: Optional[np.ndarray],
    icc: float = 0.0,
) -> Tuple[int, float]:
    """Compute conservative (n_eff, d_eff) via min(n_disc, Kish, ICC/unique-entity)."""
    if entity_ids_disc is None or n_disc == 0:
        return n_disc, 1.0
    _, counts = np.unique(entity_ids_disc, return_counts=True)
    kish_n_eff = int(np.floor((counts.sum() ** 2) / np.sum(counts ** 2)))
    m_bar = float(np.mean(counts))
    if icc > 0.0:
        icc_n_eff = int(np.floor(n_disc / max(1.0, 1.0 + (m_bar - 1.0) * icc)))
    else:
        icc_n_eff = min(n_disc, len(counts))
    n_eff = min(n_disc, kish_n_eff, icc_n_eff)
    d_eff = n_disc / max(n_eff, 1)
    return n_eff, float(d_eff)


def estimate_cluster_icc(values: Sequence[float], entity_ids: Sequence) -> float:
    """
    One-way random-effects ANOVA estimator of intra-class correlation (ICC)
    clipped to [0.0, 1.0]. Returns 0.0 when each entity appears at most once.
    """
    x = np.asarray(values, dtype=float)
    g = np.asarray(entity_ids, dtype=str)
    mask = np.isfinite(x)
    x, g = x[mask], g[mask]
    n = len(x)
    if n < 3:
        return 0.0
    uniq, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    k = len(uniq)
    if k < 2 or k == n:
        return 0.0

    grand_mean = float(np.mean(x))
    group_sums = np.bincount(inv, weights=x)
    group_means = group_sums / counts

    ssb = float(np.sum(counts * (group_means - grand_mean) ** 2))
    ssw = float(np.sum((x - group_means[inv]) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n - k)

    # Effective cluster size n0 for unbalanced designs
    n0 = (n - float(np.sum(counts ** 2)) / n) / (k - 1)
    if n0 <= 0.0:
        return 0.0
    denom = msb + (n0 - 1.0) * msw
    if denom <= 0.0:
        return 0.0
    icc = (msb - msw) / denom
    return float(np.clip(icc, 0.0, 1.0))


def label_free_discordant_capacity(
    pred_model: Sequence[float],
    pred_baseline: Sequence[float],
    task: str = "classification",
    entity_ids: Optional[Sequence] = None,
    tie_tol: float = 1e-12,
    icc: float = 0.0,
    fallback_non_tie_rate: Optional[float] = None,
) -> Tuple[int, int, float, float, str]:
    """
    Outcome-blind discordant capacity estimation (NEVER reads y_true).

    Returns: (n_eff_proj, n_disc_proj, non_tie_rate, d_eff, method)
      - Binary classification (<=2 distinct predicted classes across both models):
        pred_model != pred_baseline is 100% EXACT and 100% outcome-blind.
      - Multiclass / regression: uses train-estimated fallback_non_tie_rate * Kish capacity
        if provided, else pred_model != pred_baseline disagreement capacity.
    """
    a = np.asarray(pred_model)
    b = np.asarray(pred_baseline)
    if len(a) != len(b):
        raise ValueError("pred_model and pred_baseline must have equal length.")
    n_total = int(len(a))
    if n_total == 0:
        return 0, 0, 0.0, 1.0, "empty"

    ent_full = np.asarray(entity_ids, dtype=str) if entity_ids is not None else None

    if task == "classification":
        uniq_vals = set(a.tolist()).union(set(b.tolist()))
        disagree = (a != b)
        if len(uniq_vals) <= 2:
            # Exact for binary classification: disagreement <=> exactly one model is right.
            n_disc = int(disagree.sum())
            non_tie_rate = n_disc / n_total
            ent_sub = ent_full[disagree] if ent_full is not None else None
            n_eff, d_eff = _cluster_effective_n(n_disc, ent_sub, icc=icc)
            return n_eff, n_disc, round(non_tie_rate, 6), round(d_eff, 4), "exact_binary_disagreement"
        # Multiclass
        if fallback_non_tie_rate is not None:
            cap_eff, d_eff = _cluster_effective_n(n_total, ent_full, icc=icc)
            n_eff = int(np.floor(cap_eff * fallback_non_tie_rate))
            n_disc = int(np.floor(n_total * fallback_non_tie_rate))
            return n_eff, n_disc, round(fallback_non_tie_rate, 6), round(d_eff, 4), "train_rate_projection"
        n_disc = int(disagree.sum())
        non_tie_rate = n_disc / n_total
        ent_sub = ent_full[disagree] if ent_full is not None else None
        n_eff, d_eff = _cluster_effective_n(n_disc, ent_sub, icc=icc)
        return n_eff, n_disc, round(non_tie_rate, 6), round(d_eff, 4), "multiclass_disagreement_upper_bound"

    if task == "regression":
        disagree = np.abs(a.astype(float) - b.astype(float)) > tie_tol
        if fallback_non_tie_rate is not None:
            cap_eff, d_eff = _cluster_effective_n(n_total, ent_full, icc=icc)
            n_eff = int(np.floor(cap_eff * fallback_non_tie_rate))
            n_disc = int(np.floor(n_total * fallback_non_tie_rate))
            return n_eff, n_disc, round(fallback_non_tie_rate, 6), round(d_eff, 4), "train_rate_projection"
        n_disc = int(disagree.sum())
        non_tie_rate = n_disc / n_total
        ent_sub = ent_full[disagree] if ent_full is not None else None
        n_eff, d_eff = _cluster_effective_n(n_disc, ent_sub, icc=icc)
        return n_eff, n_disc, round(non_tie_rate, 6), round(d_eff, 4), "regression_disagreement"

    raise ValueError(f"Unsupported task: {task!r}.")


def extract_discordant_wins(
    y_true: Sequence[float],
    pred_model: Sequence[float],
    pred_baseline: Sequence[float],
    task: str = "classification",
    entity_ids: Optional[Sequence] = None,
    tie_tol: float = 1e-12,
    icc: float = 0.0,
) -> PairSummary:
    """Convert paired ML predictions into exact integer binary discordant wins."""
    y = np.asarray(y_true)
    a = np.asarray(pred_model)
    b = np.asarray(pred_baseline)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("y_true, pred_model, and pred_baseline must have equal length.")
    if entity_ids is not None and len(entity_ids) != len(y):
        raise ValueError("entity_ids must have the same length as y_true.")
    if not (0.0 <= icc <= 1.0):
        raise ValueError("icc must be in [0.0, 1.0].")

    if task == "classification":
        err_a = (a != y).astype(float)
        err_b = (b != y).astype(float)
    elif task == "regression":
        err_a = np.abs(y.astype(float) - a.astype(float))
        err_b = np.abs(y.astype(float) - b.astype(float))
    else:
        raise ValueError(f"Unsupported task: {task!r}. Use 'classification' or 'regression'.")

    diff = err_b - err_a  # > 0 means model A beats baseline B
    non_tie = np.abs(diff) > tie_tol
    wins = (diff[non_tie] > 0).astype(int)

    n_total = int(len(y))
    n_disc = int(non_tie.sum())
    n_ties = n_total - n_disc
    tie_rate = n_ties / max(n_total, 1)
    k_raw = int(wins.sum())
    net_lift = (2 * k_raw - n_disc) / max(n_total, 1)

    entities: Set[str] = set()
    ent_arr = None
    if entity_ids is not None and n_disc > 0:
        ent_arr = np.asarray(entity_ids, dtype=str)[non_tie]
        entities = set(ent_arr.tolist())

    n_eff, d_eff = _cluster_effective_n(n_disc, ent_arr, icc=icc)
    k_eff = int(np.floor(k_raw / d_eff)) if d_eff > 1.0 else k_raw

    return PairSummary(
        wins=wins,
        n_total=n_total,
        n_ties=n_ties,
        tie_rate=round(tie_rate, 4),
        n_discordant=n_disc,
        k_raw=k_raw,
        net_lift=round(net_lift, 6),
        n_eff=n_eff,
        k_eff=k_eff,
        d_eff=round(d_eff, 4),
        entities=entities,
    )


def check_split_independence(
    cal_entities: Set[str],
    test_entities: Set[str],
    cal_times: Optional[Sequence[float]] = None,
    test_times: Optional[Sequence[float]] = None,
    domain_separated: bool = False,
) -> Tuple[bool, str]:
    """
    RT3 Interlock: conjunctive sqrt(alpha/m) requires BOTH:
      1. Zero entity overlap between cal and test, AND
      2. Strict temporal separation (max(cal_t) < min(test_t)) OR explicit domain_separated=True.
    Note: Even when structurally separated, shared latent regime shocks can correlate splits (B3);
    default safe mode remains strict_v262 (alpha/m).
    """
    overlap = len(cal_entities.intersection(test_entities))
    if overlap > 0:
        return False, f"entity_overlap={overlap}"

    if domain_separated:
        return True, "disjoint_entities+domain_separated"

    if cal_times is not None and test_times is not None and len(cal_times) > 0 and len(test_times) > 0:
        if float(np.max(cal_times)) < float(np.min(test_times)):
            return True, "disjoint_entities+temporal_separated"
        return False, "temporal_overlap_or_shared_regime"

    return False, "missing_temporal_or_domain_separation_proof"
