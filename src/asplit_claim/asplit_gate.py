"""
asplit_gate.py (v0.2.0) — Outcome-Blind ASPLIT (T, S, E) Pre-Lock Power Gate.

Strict P1/P2/P5 Invariant (RT6 & Pre-Lock Pruning):
  - plan_hypotheses() NEVER reads y_true on cal, test, or ood!
  - Uses exact outcome-blind disagreement capacity for binary classification
    (pred_model != pred_baseline) or optional train-split non-tie rates for multiclass/regression.
  - Because pruning is 100% outcome-blind across cal/test/ood, excluding PRUNED_UNDERPOWERED
    variants from m_eff BEFORE locking the SplitLedger strictly preserves FWER <= alpha.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional
import pandas as pd

from . import ml_pair as MP
from . import power_gate as PG

RouteStatus = Literal["FEASIBLE_ID_OOD", "IN_DOMAIN_ONLY", "PRUNED_UNDERPOWERED"]


@dataclass
class HypothesisPlan:
    hypothesis_id: str
    pattern_tse: str
    route: RouteStatus
    mode_allowed: PG.Mode
    independence_reason: str
    n_raw_cal: int
    n_eff_cal: int
    cal_eff_pct: float
    n_raw_test: int
    proj_n_eff_test: int
    n_raw_ood: int
    proj_n_eff_ood: int
    non_tie_rate_cal: float
    d_eff_cal: float
    capacity_method: str
    m_eff_family: int
    mde_id_80: Optional[float]
    reason: str


def detect_tse_pattern(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ood_df: Optional[pd.DataFrame],
    time_col: Optional[str] = None,
    space_col: Optional[str] = None,
    entity_col: Optional[str] = None,
) -> str:
    """Infer 3-bit (T, S, E) shift pattern dynamically from active axis columns."""
    ref = test_df if (ood_df is None or len(ood_df) == 0) else ood_df
    t_bit = (
        "1"
        if (
            time_col
            and time_col in cal_df.columns
            and time_col in ref.columns
            and float(cal_df[time_col].max()) < float(ref[time_col].min())
        )
        else "0"
    )
    s_bit = (
        "1"
        if (
            space_col
            and space_col in cal_df.columns
            and space_col in ref.columns
            and len(set(cal_df[space_col]).intersection(set(ref[space_col]))) == 0
        )
        else "0"
    )
    e_bit = (
        "1"
        if (
            entity_col
            and entity_col in cal_df.columns
            and entity_col in ref.columns
            and len(set(cal_df[entity_col].astype(str)).intersection(set(ref[entity_col].astype(str)))) == 0
        )
        else "0"
    )
    return f"{t_bit}{s_bit}{e_bit}"


def plan_hypotheses(
    splits: Dict[str, pd.DataFrame],
    hypotheses: Dict[str, str],
    baseline_col: str,
    y_col: Optional[str] = None,
    task: str = "classification",
    requested_mode: PG.Mode = "strict_v262",
    time_col: Optional[str] = None,
    space_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    icc: float = 0.0,
    min_n: int = PG.MIN_CLEAN_N,
) -> List[HypothesisPlan]:
    """
    Outcome-blind Pre-Lock Power Gate across all submitted hypotheses.
    NEVER accesses y_col on cal, test, or ood. (If a separate 'train' split is present
    and y_col is provided, train may be used for multiclass/regression non-tie rates.)
    Computes valid m_eff = number of non-pruned hypotheses for MDE & downstream gating.
    """
    cal_df = splits["cal"]
    test_df = splits["test"]
    ood_df = splits.get("ood")
    train_df = splits.get("train")
    if len(hypotheses) < 1:
        raise ValueError("At least one hypothesis must be submitted.")

    cal_ent = set(cal_df[entity_col].astype(str)) if (entity_col and entity_col in cal_df.columns) else set()
    tst_ent = set(test_df[entity_col].astype(str)) if (entity_col and entity_col in test_df.columns) else set()
    cal_t = cal_df[time_col].values if (time_col and time_col in cal_df.columns) else None
    tst_t = test_df[time_col].values if (time_col and time_col in test_df.columns) else None
    domain_sep = bool(
        space_col
        and space_col in cal_df.columns
        and space_col in test_df.columns
        and len(set(cal_df[space_col]).intersection(set(test_df[space_col]))) == 0
    )

    is_indep, indep_reason = MP.check_split_independence(
        cal_entities=cal_ent,
        test_entities=tst_ent,
        cal_times=cal_t,
        test_times=tst_t,
        domain_separated=domain_sep,
    )
    mode_allowed: PG.Mode = requested_mode if (requested_mode == "strict_v262" or is_indep) else "strict_v262"
    pattern = detect_tse_pattern(cal_df, test_df, ood_df, time_col, space_col, entity_col)

    cal_ent_col = cal_df[entity_col] if (entity_col and entity_col in cal_df.columns) else None
    tst_ent_col = test_df[entity_col] if (entity_col and entity_col in test_df.columns) else None
    ood_ent_col = (
        ood_df[entity_col]
        if (ood_df is not None and len(ood_df) > 0 and entity_col and entity_col in ood_df.columns)
        else None
    )

    # Pass 1: outcome-blind effective capacity & routing per hypothesis
    prelim = []
    for h_id, pred_col in hypotheses.items():
        train_rate = None
        if train_df is not None and len(train_df) > 0 and y_col and y_col in train_df.columns:
            ps_tr = MP.extract_discordant_wins(
                train_df[y_col], train_df[pred_col], train_df[baseline_col], task=task
            )
            train_rate = 1.0 - ps_tr.tie_rate

        n_eff_cal, _, rate_cal, d_eff_cal, method = MP.label_free_discordant_capacity(
            cal_df[pred_col], cal_df[baseline_col], task=task,
            entity_ids=cal_ent_col, icc=icc, fallback_non_tie_rate=train_rate,
        )
        n_eff_tst, _, _, _, _ = MP.label_free_discordant_capacity(
            test_df[pred_col], test_df[baseline_col], task=task,
            entity_ids=tst_ent_col, icc=icc, fallback_non_tie_rate=train_rate,
        )
        if ood_df is not None and len(ood_df) > 0:
            n_eff_ood, _, _, _, _ = MP.label_free_discordant_capacity(
                ood_df[pred_col], ood_df[baseline_col], task=task,
                entity_ids=ood_ent_col, icc=icc, fallback_non_tie_rate=train_rate,
            )
            n_raw_ood = int(len(ood_df))
        else:
            n_eff_ood, n_raw_ood = 0, 0

        if n_eff_cal < min_n or n_eff_tst < min_n:
            route: RouteStatus = "PRUNED_UNDERPOWERED"
            reason = f"Outcome-blind n_eff < {min_n} (cal={n_eff_cal}, test={n_eff_tst}); excluded before lock"
        elif n_eff_ood >= min_n:
            route = "FEASIBLE_ID_OOD"
            reason = f"ID+OOD feasible (n_eff: cal={n_eff_cal}, test={n_eff_tst}, ood={n_eff_ood})"
        else:
            route = "IN_DOMAIN_ONLY"
            reason = f"OOD n_eff={n_eff_ood} < {min_n}; downgraded to ID-only (OOD not locked/evaluated)"

        prelim.append((h_id, route, reason, n_eff_cal, n_eff_tst, n_eff_ood, n_raw_ood, rate_cal, d_eff_cal, method))

    # Valid outcome-blind multiplicity m_eff = surviving hypotheses
    m_eff = sum(1 for item in prelim if item[1] != "PRUNED_UNDERPOWERED")

    # Pass 2: compute 80% MDE at m_eff for surviving hypotheses
    plans: List[HypothesisPlan] = []
    n_raw_cal = int(len(cal_df))
    n_raw_tst = int(len(test_df))
    for h_id, route, reason, n_eff_cal, n_eff_tst, n_eff_ood, n_raw_ood, rate_cal, d_eff_cal, method in prelim:
        mde = (
            PG.mde_two_split(n_eff_cal, n_eff_tst, m_eff, mode=mode_allowed, min_n=min_n)
            if (route != "PRUNED_UNDERPOWERED" and m_eff > 0)
            else None
        )
        plans.append(
            HypothesisPlan(
                hypothesis_id=h_id,
                pattern_tse=pattern,
                route=route,
                mode_allowed=mode_allowed,
                independence_reason=indep_reason,
                n_raw_cal=n_raw_cal,
                n_eff_cal=n_eff_cal,
                cal_eff_pct=round(100.0 * n_eff_cal / max(n_raw_cal, 1), 1),
                n_raw_test=n_raw_tst,
                proj_n_eff_test=n_eff_tst,
                n_raw_ood=n_raw_ood,
                proj_n_eff_ood=n_eff_ood,
                non_tie_rate_cal=round(rate_cal, 4),
                d_eff_cal=d_eff_cal,
                capacity_method=method,
                m_eff_family=m_eff,
                mde_id_80=mde,
                reason=reason,
            )
        )
    return plans
