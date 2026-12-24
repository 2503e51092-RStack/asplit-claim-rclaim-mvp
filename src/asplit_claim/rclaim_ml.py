"""
rclaim_ml.py (v0.2.0) — RCLAIM (Lantern Arm) for ML Hypothesis Diagnostics.

Fixes B4 & M3:
  - Removes the artificial 50-sample floor bug on n_req_per_split.
  - Routes OOD_SHIFT to ood_win_rate: when ood_win_rate <= 0.55, returns n_req_per_split=None
    with an explicit redesign recommendation (no finite n can rescue an effect below threshold).
  - Computes exact Clopper-Pearson n_req_null_expected and n_req_null_80 for STAT_NULL
    (publishable equivalence null CP_upper < thr - eq_margin).
  - Computes actionable n_req_raw_floor for UNDERPOWERED hypotheses using observed non-tie rate & d_eff.

HARD INVARIANT:
  RCLAIM MUST NEVER emit claim=True / certified=True.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import power_gate as PG


@dataclass(frozen=True)
class LanternDiagnostic:
    hypothesis: str
    lantern_rank: int
    diagnosis: str                      # PASS_LOCK | UNDERPOWERED | OOD_SHIFT | TIE_MIRAGE | STAT_NULL | EQUIVALENCE_NULL
    published_null: bool                # True if CP_upper(k_test, n_test, alpha/m_eff) < thr - eq_margin
    test_ucb: Optional[float]
    n_req_claim_per_split: Optional[int]     # eff n/split to confirm win_rate > 0.55 at 80% power (None if p_hat <= 0.55)
    n_req_null_expected: Optional[int]       # eff n to clear CP_upper < thr - eq_margin at point p_hat
    n_req_null_80: Optional[int]             # eff n for 80% power to publish equivalence null
    n_req_raw_floor: Optional[int]           # raw rows/split needed to clear MIN_CLEAN_N floor for UNDERPOWERED
    action_note: str
    claim_emitted: bool = False         # HARD INVARIANT: always False in RCLAIM


def _n_req_claim_binomial(
    p_hat: float,
    alpha_split: float,
    thr: float = PG.THR,
    power: float = 0.80,
) -> Optional[int]:
    """Asymptotic effective n/split to clear thr at level alpha_split with 80% power (no artificial floor)."""
    if not np.isfinite(p_hat) or p_hat <= thr + 1e-6 or p_hat >= 0.9999:
        return None
    z_a = float(norm.ppf(1.0 - alpha_split))
    z_b = float(norm.ppf(power))
    n = ((z_a + z_b) ** 2) * p_hat * (1.0 - p_hat) / ((p_hat - thr) ** 2)
    return int(np.ceil(n))


def diagnose_family(
    verdicts_df: pd.DataFrame,
    m_eff: Optional[int] = None,
    eq_margin: float = 0.02,
    thr: float = PG.THR,
    alpha: float = PG.ALPHA,
) -> pd.DataFrame:
    """
    Generate RCLAIM lantern diagnostics from LOCK arm verdicts.
    Ranks hypotheses by observed performance without ever certifying any hypothesis.
    """
    df = verdicts_df.copy()
    if m_eff is None:
        m_vals = df["m_eff"].dropna().unique() if "m_eff" in df.columns else []
        m_eff = int(m_vals[0]) if len(m_vals) > 0 and int(m_vals[0]) > 0 else max(len(df), 1)
    m_eff = max(int(m_eff), 1)

    df["_sort_key"] = df["test_win_rate"].fillna(-1.0)
    df = df.sort_values("_sort_key", ascending=False).reset_index(drop=True)

    out: List[LanternDiagnostic] = []
    for idx, row in df.iterrows():
        verdict_str = str(row["verdict"])
        a_s = float(row["alpha_split"]) if pd.notna(row["alpha_split"]) else (alpha / m_eff)
        n_t = int(row["n_eff_test"]) if pd.notna(row["n_eff_test"]) else 0
        k_t = int(row["k_test"]) if pd.notna(row["k_test"]) else -1
        p_test = float(row["test_win_rate"]) if pd.notna(row["test_win_rate"]) else np.nan
        p_ood = float(row["ood_win_rate"]) if ("ood_win_rate" in row and pd.notna(row["ood_win_rate"])) else np.nan

        ucb = None
        pub_null = False
        if k_t >= 0 and n_t >= PG.MIN_CLEAN_N:
            ucb = round(PG.clopper_pearson_ucb(k_t, n_t, alpha / m_eff), 4)
            pub_null = bool(ucb < (thr - eq_margin))

        n_req_claim: Optional[int] = None
        n_req_null_exp: Optional[int] = None
        n_req_null_80: Optional[int] = None
        n_req_raw: Optional[int] = None

        if bool(row["cross_domain_certified"]):
            diag = "PASS_LOCK"
            note = "Certified cross-domain by CLAIM lock arm; no additional sampling needed."
        elif "PRUNED" in verdict_str or "UNDERPOWERED" in verdict_str:
            diag = "UNDERPOWERED"
            non_tie = float(row["non_tie_rate_cal"]) if ("non_tie_rate_cal" in row and pd.notna(row["non_tie_rate_cal"])) else np.nan
            d_eff = float(row["d_eff_cal"]) if ("d_eff_cal" in row and pd.notna(row["d_eff_cal"])) else 1.0
            if np.isfinite(non_tie) and non_tie > 0.0:
                n_req_raw = int(np.ceil(PG.MIN_CLEAN_N * max(d_eff, 1.0) / non_tie))
                note = (
                    f"Pre-lock n_eff below floor {PG.MIN_CLEAN_N} (non_tie={non_tie:.1%}, d_eff={d_eff:.2f}); "
                    f"collect ~{n_req_raw:,} raw rows/split to clear floor."
                )
            else:
                note = "Zero observed discordant pairs; model identical to baseline."
        elif "OOD_FAIL" in verdict_str:
            diag = "OOD_SHIFT"
            if np.isfinite(p_ood) and p_ood <= thr:
                n_req_claim = None
                note = (
                    f"OOD win rate ({p_ood:.4f}) <= {thr:.2f}; no finite n fixes this — "
                    f"redesign model or inspect domain shift."
                )
            elif np.isfinite(p_ood):
                n_req_claim = _n_req_claim_binomial(p_ood, alpha / m_eff, thr=0.50)
                note = f"OOD shift/margin failed at p_ood={p_ood:.4f}; estimated n_req_ood={n_req_claim}."
            else:
                note = "OOD check failed without valid OOD win rate."
        elif "TIE_MIRAGE" in verdict_str:
            diag = "TIE_MIRAGE"
            note = "Blocked by tie-rate/net-lift overclaim guard; improve full-sample net lift."
        elif pub_null:
            diag = "EQUIVALENCE_NULL"
            note = f"Publishable null: test CP_upper ({ucb:.4f}) < {thr - eq_margin:.2f}."
        else:
            diag = "STAT_NULL"
            if np.isfinite(p_test) and p_test > thr:
                n_req_claim = _n_req_claim_binomial(p_test, a_s, thr=thr)
                note = f"Positive trend (p={p_test:.4f}) underpowered for lock; need ~{n_req_claim} eff pairs/split."
            elif np.isfinite(p_test):
                n_req_null_exp, n_req_null_80 = PG.solve_equivalence_null_n(
                    p_hat=p_test, alpha_adj=alpha / m_eff, thr=thr, eq_margin=eq_margin
                )
                if n_req_null_80 is not None:
                    note = (
                        f"Effect <= {thr:.2f} (p={p_test:.4f}); to publish equivalence null (<{thr - eq_margin:.2f}) "
                        f"need ~{n_req_null_exp} eff pairs (expected) / ~{n_req_null_80} (80% power)."
                    )
                else:
                    note = (
                        f"Effect ({p_test:.4f}) lies inside equivalence buffer [{thr - eq_margin:.2f}, {thr:.2f}]; "
                        f"neither claim nor equivalence null is provable."
                    )
            else:
                note = "Rejected without sufficient test estimate."

        out.append(
            LanternDiagnostic(
                hypothesis=str(row["hypothesis"]),
                lantern_rank=idx + 1,
                diagnosis=diag,
                published_null=pub_null,
                test_ucb=ucb,
                n_req_claim_per_split=n_req_claim,
                n_req_null_expected=n_req_null_exp,
                n_req_null_80=n_req_null_80,
                n_req_raw_floor=n_req_raw,
                action_note=note,
                claim_emitted=False,
            )
        )

    res = pd.DataFrame([asdict(x) for x in out])
    assert not bool(res["claim_emitted"].any()), "FATAL: RCLAIM collapsed lock/lantern boundary."
    return res
