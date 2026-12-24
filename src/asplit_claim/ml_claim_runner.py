"""
ml_claim_runner.py (v0.2.0) — Pre-Lock Pruned, Single-Shot ML Hypothesis Gate (LOCK arm).

Pipeline order (v0.2.0):
  1. Outcome-blind ASPLIT Power Gate (NEVER touches cal/test/ood y_true).
  2. Prune dead variants BEFORE locking SplitLedger.
     - If 0 hypotheses survive -> ABORT without burning SplitLedger (ledger_locked=False).
  3. Set m_eff = |H_surviving| (valid FWER <= alpha under outcome-blind pruning).
  4. Lock SplitLedger ONLY for surviving hypotheses (and OOD only if >=1 FEASIBLE_ID_OOD),
     committing (cal_sha256, test_sha256, ood_sha256, family_sha256, m_eff, mode, icc) to hash.
  5. Evaluate surviving hypotheses on integer effective wins with A1 hand-check columns.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd

from . import ml_pair as MP
from . import power_gate as PG
from . import asplit_gate as AG

OOD_NI_FLOOR = 0.50
OOD_MAX_SHIFT = 0.10


class SplitLedger:
    """Single-shot SHA-256 split + protocol lock with optional JSON disk persistence."""

    def __init__(self, ledger_path: Optional[str | Path] = None):
        self._committed_hashes: Set[str] = set()
        self._seen_ids: Dict[str, Set[str]] = {}
        self.ledger_path = Path(ledger_path) if ledger_path else None
        if self.ledger_path and self.ledger_path.exists():
            self._load()

    @staticmethod
    def _hash_items(items: Sequence[str]) -> str:
        payload = json.dumps(sorted(str(x) for x in items), separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _hash_dict(obj: Dict[str, Any]) -> str:
        payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _save(self) -> None:
        if not self.ledger_path:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "committed_hashes": sorted(self._committed_hashes),
            "seen_ids": {k: sorted(v) for k, v in self._seen_ids.items()},
        }
        self.ledger_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self) -> None:
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        self._committed_hashes = set(data.get("committed_hashes", []))
        self._seen_ids = {k: set(v) for k, v in data.get("seen_ids", {}).items()}

    def lock_splits(
        self,
        cal_ids: Sequence,
        test_ids: Sequence,
        ood_ids: Optional[Sequence] = None,
        hypotheses: Optional[Sequence[str]] = None,
        protocol_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        c_list = list(cal_ids)
        t_list = list(test_ids)
        c_set = {str(x) for x in c_list}
        t_set = {str(x) for x in t_list}
        o_list = list(ood_ids) if ood_ids is not None else []
        o_set = {str(x) for x in o_list}

        if len(c_set) != len(c_list):
            raise ValueError("LEDGER_VIOLATION: Duplicate IDs inside cal split.")
        if len(t_set) != len(t_list):
            raise ValueError("LEDGER_VIOLATION: Duplicate IDs inside test split.")
        if len(o_set) != len(o_list):
            raise ValueError("LEDGER_VIOLATION: Duplicate IDs inside ood split.")
        if c_set.intersection(t_set):
            raise ValueError("LEDGER_VIOLATION: cal_ids and test_ids overlap.")
        if o_set and (c_set.intersection(o_set) or t_set.intersection(o_set)):
            raise ValueError("LEDGER_VIOLATION: ood_ids overlap with cal_ids or test_ids.")

        receipt: Dict[str, Any] = {
            "ledger_locked": True,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cal_sha256": self._hash_items(list(c_set))[:16],
            "test_sha256": self._hash_items(list(t_set))[:16],
            "ood_sha256": self._hash_items(list(o_set))[:16] if o_set else "NOT_LOCKED",
            "family_sha256": self._hash_items(list(hypotheses))[:16] if hypotheses else "UNSPECIFIED",
        }
        if protocol_meta:
            receipt["protocol_sha256"] = self._hash_dict(protocol_meta)[:16]

        # Split-replay check: block re-using the same (cal, test) splits even if user changes mode/ICC/m (B2)
        split_combo_hash = self._hash_items([receipt["cal_sha256"], receipt["test_sha256"]])
        if split_combo_hash in self._committed_hashes:
            raise ValueError("LEDGER_VIOLATION: Single-shot split replay detected (blocks post-hoc mode/m/ICC switching).")

        for role, id_set in (("cal", c_set), ("test", t_set)):
            for prev_role, prev_set in self._seen_ids.items():
                if prev_role != role and len(id_set.intersection(prev_set)) > 0:
                    raise ValueError(f"LEDGER_VIOLATION: Role rotation detected ({prev_role} -> {role}).")

        self._committed_hashes.add(split_combo_hash)
        self._seen_ids["cal"] = self._seen_ids.get("cal", set()).union(c_set)
        self._seen_ids["test"] = self._seen_ids.get("test", set()).union(t_set)
        self._save()
        return receipt


def run_ml_claim_audit(
    splits: Dict[str, pd.DataFrame],
    hypotheses: Dict[str, str],
    id_col: str,
    y_col: str,
    baseline_col: str,
    ledger: SplitLedger,
    task: str = "classification",
    requested_mode: PG.Mode = "strict_v262",
    time_col: Optional[str] = None,
    space_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    icc: Optional[float] = None,
    data_label: str = "UNSPECIFIED",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the LOCK arm (ASPLIT + CLAIM v0.2.0, text_guardrails=False):
      1. Auto-estimate ICC if icc is None (using label-free baseline predictions on cal if multi-row clusters exist).
      2. Run outcome-blind ASPLIT Power Gate BEFORE locking splits.
      3. Prune underpowered variants; abort WITHOUT burning SplitLedger if 0 survive.
      4. Lock SplitLedger ONLY for surviving hypotheses (m_eff) and evaluate.
    """
    cal_df, test_df, ood_df = splits["cal"], splits["test"], splits.get("ood")

    # M5: Estimate cluster ICC if entity_col is present; never silently default to 0 on multi-row entities
    icc_estimated = 0.0
    if entity_col and entity_col in cal_df.columns and len(cal_df) > 0:
        if cal_df[entity_col].nunique() < len(cal_df):
            # Outcome-blind proxy ICC on baseline predictions
            icc_estimated = round(MP.estimate_cluster_icc(cal_df[baseline_col].values, cal_df[entity_col].values), 4)
    icc_used = icc_estimated if icc is None else float(icc)
    icc_override_warning = bool(icc is not None and icc_estimated > 0.05 and float(icc) < icc_estimated - 0.05)

    # Step 1: Outcome-blind pre-lock planning (NEVER reads cal/test/ood y_true)
    plans = AG.plan_hypotheses(
        splits=splits,
        hypotheses=hypotheses,
        baseline_col=baseline_col,
        y_col=y_col,
        task=task,
        requested_mode=requested_mode,
        time_col=time_col,
        space_col=space_col,
        entity_col=entity_col,
        icc=icc_used,
    )

    surviving = [p for p in plans if p.route != "PRUNED_UNDERPOWERED"]
    pruned = [p for p in plans if p.route == "PRUNED_UNDERPOWERED"]
    m_submitted = len(plans)
    m_eff = len(surviving)
    any_ood_feasible = any(p.route == "FEASIBLE_ID_OOD" for p in surviving)

    # Step 2: Abort WITHOUT burning SplitLedger if 0 hypotheses survive power gate
    if m_eff == 0:
        receipt: Dict[str, Any] = {
            "ledger_locked": False,
            "aborted_pre_lock": True,
            "reason": "ALL_HYPOTHESES_PRUNED_UNDERPOWERED",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_label": data_label,
            "m_submitted": m_submitted,
            "m_eff": 0,
            "requested_mode": requested_mode,
            "mode_allowed": plans[0].mode_allowed,
            "icc_estimated": icc_estimated,
            "icc_used": icc_used,
            "text_guardrails": False,
        }
        rows = [
            {
                "hypothesis": p.hypothesis_id,
                "pattern_tse": p.pattern_tse,
                "route": p.route,
                "mode_used": p.mode_allowed,
                "m_eff": 0,
                "alpha_split": np.nan,
                "n_raw_cal": p.n_raw_cal,
                "k_cal": np.nan,
                "n_eff_cal": p.n_eff_cal,
                "cal_p": np.nan,
                "cal_lcb": np.nan,
                "n_raw_test": p.n_raw_test,
                "k_test": np.nan,
                "n_eff_test": p.proj_n_eff_test,
                "test_p": np.nan,
                "test_lcb": np.nan,
                "acc_base_test": np.nan,
                "acc_model_test": np.nan,
                "test_win_rate": np.nan,
                "non_tie_rate_cal": p.non_tie_rate_cal,
                "d_eff_cal": p.d_eff_cal,
                "tie_rate_test": np.nan,
                "net_lift_test": np.nan,
                "k_ood": np.nan,
                "n_eff_ood": p.proj_n_eff_ood,
                "ood_win_rate": np.nan,
                "ood_lcb": np.nan,
                "ood_status": "NOT_EVALUATED (aborted pre-lock)",
                "baseline_flag": "PRUNED",
                "in_domain_certified": False,
                "cross_domain_certified": False,
                "verdict": f"PRUNED_PRE_LOCK ({p.reason})",
            }
            for p in plans
        ]
        return pd.DataFrame(rows), receipt

    # Step 3: Lock SplitLedger ONLY for surviving family (m_eff) and OOD only if needed
    protocol_meta = {
        "m_submitted": m_submitted,
        "m_eff": m_eff,
        "surviving_hypotheses": sorted(p.hypothesis_id for p in surviving),
        "pruned_hypotheses": sorted(p.hypothesis_id for p in pruned),
        "requested_mode": requested_mode,
        "mode_allowed": plans[0].mode_allowed,
        "icc_used": icc_used,
        "task": task,
    }
    receipt = ledger.lock_splits(
        cal_df[id_col].tolist(),
        test_df[id_col].tolist(),
        ood_df[id_col].tolist() if (any_ood_feasible and ood_df is not None and len(ood_df) > 0) else None,
        hypotheses=[p.hypothesis_id for p in surviving],
        protocol_meta=protocol_meta,
    )
    receipt.update({
        "aborted_pre_lock": False,
        "data_label": data_label,
        "m_submitted": m_submitted,
        "m_eff": m_eff,
        "pruned_pre_lock": [p.hypothesis_id for p in pruned],
        "requested_mode": requested_mode,
        "mode_allowed": plans[0].mode_allowed,
        "independence_reason": plans[0].independence_reason,
        "conjunctive_risk_warning": (
            "CONJUNCTIVE_FWER_RISK: sqrt(alpha/m) requires statistical independence of cal & test; "
            "at rho=0.5 FWER breaches alpha (0.126-0.150). Prefer strict_v262 unless independence is assured."
            if plans[0].mode_allowed == "conjunctive"
            else "NONE (strict_v262 alpha/m active)"
        ),
        "icc_estimated": icc_estimated,
        "icc_used": icc_used,
        "icc_override_warning": icc_override_warning,
        "text_guardrails": False,
    })

    # Step 4: Evaluate surviving hypotheses at valid multiplicity m_eff
    rows: List[Dict[str, Any]] = []
    for plan in plans:
        pred_col = hypotheses[plan.hypothesis_id]
        if plan.route == "PRUNED_UNDERPOWERED":
            rows.append({
                "hypothesis": plan.hypothesis_id,
                "pattern_tse": plan.pattern_tse,
                "route": plan.route,
                "mode_used": plan.mode_allowed,
                "m_eff": m_eff,
                "alpha_split": round(PG.per_split_alpha(m_eff, mode=plan.mode_allowed), 6),
                "n_raw_cal": plan.n_raw_cal,
                "k_cal": np.nan,
                "n_eff_cal": plan.n_eff_cal,
                "cal_p": np.nan,
                "cal_lcb": np.nan,
                "n_raw_test": plan.n_raw_test,
                "k_test": np.nan,
                "n_eff_test": plan.proj_n_eff_test,
                "test_p": np.nan,
                "test_lcb": np.nan,
                "acc_base_test": np.nan,
                "acc_model_test": np.nan,
                "test_win_rate": np.nan,
                "non_tie_rate_cal": plan.non_tie_rate_cal,
                "d_eff_cal": plan.d_eff_cal,
                "tie_rate_test": np.nan,
                "net_lift_test": np.nan,
                "k_ood": np.nan,
                "n_eff_ood": plan.proj_n_eff_ood,
                "ood_win_rate": np.nan,
                "ood_lcb": np.nan,
                "ood_status": "NOT_EVALUATED (pruned pre-lock)",
                "baseline_flag": "PRUNED",
                "in_domain_certified": False,
                "cross_domain_certified": False,
                "verdict": f"PRUNED_PRE_LOCK ({plan.reason})",
            })
            continue

        ps_cal = MP.extract_discordant_wins(
            cal_df[y_col], cal_df[pred_col], cal_df[baseline_col],
            task=task, entity_ids=cal_df[entity_col] if (entity_col and entity_col in cal_df.columns) else None, icc=icc_used,
        )
        ps_tst = MP.extract_discordant_wins(
            test_df[y_col], test_df[pred_col], test_df[baseline_col],
            task=task, entity_ids=test_df[entity_col] if (entity_col and entity_col in test_df.columns) else None, icc=icc_used,
        )

        # RT5 Baseline Sanity Audit
        acc_base = float(np.mean(test_df[baseline_col] == test_df[y_col])) if task == "classification" else np.nan
        acc_mod = float(np.mean(test_df[pred_col] == test_df[y_col])) if task == "classification" else np.nan
        n_base_wins = ps_tst.n_discordant - ps_tst.k_raw
        base_flag = "OK"
        if (task == "classification" and acc_base < 0.25) or (ps_tst.n_discordant >= 50 and n_base_wins == 0):
            base_flag = "WARN_STRAWMAN_BASELINE"

        v = PG.evaluate_two_split(
            k_cal=ps_cal.k_eff, n_cal=ps_cal.n_eff,
            k_test=ps_tst.k_eff, n_test=ps_tst.n_eff,
            m=m_eff, mode=plan.mode_allowed,
            splits_independent=(plan.mode_allowed == "conjunctive"),
            cal_tie_rate=ps_cal.tie_rate, test_tie_rate=ps_tst.tie_rate,
            cal_net_lift=ps_cal.net_lift, test_net_lift=ps_tst.net_lift,
        )

        k_ood_val: Any = np.nan
        n_ood_val: Any = np.nan
        ood_rate: Any = np.nan
        ood_lcb_val: Any = np.nan
        ood_status = "NOT_EVALUATED (id_rejected)"
        cross_ok = False
        verdict = v.reason

        if v.certified and plan.route == "FEASIBLE_ID_OOD" and ood_df is not None:
            ps_ood = MP.extract_discordant_wins(
                ood_df[y_col], ood_df[pred_col], ood_df[baseline_col],
                task=task, entity_ids=ood_df[entity_col] if (entity_col and entity_col in ood_df.columns) else None, icc=icc_used,
            )
            n_ood_val = ps_ood.n_eff
            k_ood_val = ps_ood.k_eff
            if ps_ood.n_eff < PG.MIN_CLEAN_N:
                ood_status = f"UNDERPOWERED (n_eff={ps_ood.n_eff})"
                verdict = f"IN_DOMAIN_ONLY (OOD_UNDERPOWERED: n_eff={ps_ood.n_eff})"
            else:
                ood_rate = round(ps_ood.k_eff / ps_ood.n_eff, 4)
                ood_lcb_val = round(PG.clopper_pearson_lcb(ps_ood.k_eff, ps_ood.n_eff, PG.ALPHA / m_eff), 4)
                cal_rate = ps_cal.k_eff / ps_cal.n_eff
                shift = abs(cal_rate - ood_rate)
                if ood_lcb_val >= OOD_NI_FLOOR and shift <= OOD_MAX_SHIFT:
                    cross_ok = True
                    ood_status = f"PASS (lcb={ood_lcb_val:.3f}, shift={shift:.3f})"
                    verdict = "CONFIRMED_CROSS_DOMAIN"
                else:
                    ood_status = f"FAIL (lcb={ood_lcb_val:.3f}, shift={shift:.3f})"
                    verdict = f"IN_DOMAIN_ONLY (OOD_FAIL: lcb={ood_lcb_val:.3f}, shift={shift:.3f})"
        elif v.certified and plan.route == "IN_DOMAIN_ONLY":
            ood_status = "SKIPPED (route=IN_DOMAIN_ONLY)"
            verdict = "CONFIRMED_IN_DOMAIN_ONLY"
        elif not v.certified:
            ood_status = "NOT_EVALUATED (cal_or_test_rejected)"

        rows.append({
            "hypothesis": plan.hypothesis_id,
            "pattern_tse": plan.pattern_tse,
            "route": plan.route,
            "mode_used": v.mode_used,
            "m_eff": m_eff,
            "alpha_split": v.alpha_split,
            "n_raw_cal": plan.n_raw_cal,
            "k_cal": v.k_cal,
            "n_eff_cal": v.n_cal,
            "cal_p": v.cal_p,
            "cal_lcb": v.cal_lcb,
            "n_raw_test": plan.n_raw_test,
            "k_test": v.k_test,
            "n_eff_test": v.n_test,
            "test_p": v.test_p,
            "test_lcb": v.test_lcb,
            "acc_base_test": round(acc_base, 4) if np.isfinite(acc_base) else np.nan,
            "acc_model_test": round(acc_mod, 4) if np.isfinite(acc_mod) else np.nan,
            "test_win_rate": round(ps_tst.k_eff / max(ps_tst.n_eff, 1), 4),
            "non_tie_rate_cal": plan.non_tie_rate_cal,
            "d_eff_cal": plan.d_eff_cal,
            "tie_rate_test": ps_tst.tie_rate,
            "net_lift_test": ps_tst.net_lift,
            "k_ood": k_ood_val,
            "n_eff_ood": n_ood_val,
            "ood_win_rate": ood_rate,
            "ood_lcb": ood_lcb_val,
            "ood_status": ood_status,
            "baseline_flag": base_flag,
            "in_domain_certified": v.certified,
            "cross_domain_certified": cross_ok,
            "verdict": verdict,
        })

    return pd.DataFrame(rows), receipt


def export_audit_card(
    verdicts_df: pd.DataFrame,
    receipt: Dict[str, Any],
    out_dir: str | Path,
    prefix: str = "audit_card",
    rclaim_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Save hand-checkable CSV + JSON Audit Card to disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{prefix}_verdicts.csv"
    json_path = out / f"{prefix}_receipt.json"

    verdicts_df.to_csv(csv_path, index=False)
    payload: Dict[str, Any] = {
        "receipt": receipt,
        "verdicts": json.loads(verdicts_df.to_json(orient="records")),
    }
    if rclaim_df is not None:
        rclaim_csv = out / f"{prefix}_rclaim_lantern.csv"
        rclaim_df.to_csv(rclaim_csv, index=False)
        payload["rclaim_lantern"] = json.loads(rclaim_df.to_json(orient="records"))

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"verdicts_csv": str(csv_path), "receipt_json": str(json_path)}
