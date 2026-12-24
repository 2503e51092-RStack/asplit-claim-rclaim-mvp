"""
power_gate.py (v0.2.0) — Exact Integer Composite-Null Gate & Power Planner.

Modes:
  - 'strict_v262' : alpha / m on both cal and test (DEFAULT; matches frozen CLAIM v2.6.2)
  - 'conjunctive' : sqrt(alpha / m) on both cal and test (EXPERIMENTAL; requires cal ⊥ test)

Scope note (M1-M3):
  - 1-split cal boundary FWER: m * BinomSF(k_crit - 1, n, 0.55) <= alpha (under strict_v262).
  - 2-split conjunctive boundary FWER (cal ∧ test, independent):
        m * BinomSF(k_crit_cal - 1, n_cal, 0.55) * BinomSF(k_crit_test - 1, n_test, 0.55) <= alpha.
  - OOD non-inferiority is evaluated separately at alpha / m as a generalization consistency gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import numpy as np
from scipy.stats import beta, binom

THR = 0.55
ALPHA = 0.05
MIN_CLEAN_N = 50
MAX_TIE_RATE = 0.80
MIN_NET_LIFT = 0.01  # >= +1.0% net accuracy/loss lift over full sample

Mode = Literal["strict_v262", "conjunctive"]


def per_split_alpha(m: int, alpha: float = ALPHA, mode: Mode = "strict_v262") -> float:
    if m < 1:
        raise ValueError("Family size m must be >= 1.")
    if mode == "strict_v262":
        return alpha / m
    if mode == "conjunctive":
        return float(np.sqrt(alpha / m))
    raise ValueError(f"Unknown mode: {mode!r}")


def exact_binom_pval(k: int, n: int, p0: float = THR) -> float:
    """Exact upper-tail binomial p-value for H0: p <= p0 using integer (k, n)."""
    if not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer)):
        raise TypeError("exact_binom_pval requires integer k and n (B1 invariant).")
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n}).")
    return float(binom.sf(int(k) - 1, int(n), p0))


def clopper_pearson_lcb(k: int, n: int, alpha_split: float) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound at level 1 - alpha_split."""
    if not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer)):
        raise TypeError("clopper_pearson_lcb requires integer k and n (B1 invariant).")
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n}).")
    return float(beta.ppf(alpha_split, int(k), int(n) - int(k) + 1))


def clopper_pearson_ucb(k: int, n: int, alpha_split: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound (for RCLAIM null equivalence)."""
    if not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer)):
        raise TypeError("clopper_pearson_ucb requires integer k and n (B1 invariant).")
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha_split, int(k) + 1, int(n) - int(k)))


def k_crit(
    n: int,
    m: int,
    mode: Mode = "strict_v262",
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> Optional[int]:
    if n < min_n:
        return None
    a_s = per_split_alpha(m, alpha, mode)
    for k in range(int(np.floor(n * thr)), n + 1):
        if exact_binom_pval(k, n, thr) <= a_s and clopper_pearson_lcb(k, n, a_s) >= thr:
            return k
    return None


def analytic_one_split_fwer_bound(
    n: int,
    m: int,
    mode: Mode = "strict_v262",
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> float:
    """Exact 1-split union-bound FWER upper limit: min(1, m * BinomSF(k_crit - 1, n, thr))."""
    kc = k_crit(n, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    if kc is None:
        return 0.0
    return float(min(1.0, m * exact_binom_pval(kc, n, thr)))


def analytic_two_split_fwer_bound(
    n_cal: int,
    n_test: int,
    m: int,
    mode: Mode = "strict_v262",
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> float:
    """Exact 2-split (cal ∧ test) union-bound FWER upper limit at boundary null p0 = thr under cal ⊥ test."""
    kc_c = k_crit(n_cal, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    kc_t = k_crit(n_test, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    if kc_c is None or kc_t is None:
        return 0.0
    p_single = exact_binom_pval(kc_c, n_cal, thr) * exact_binom_pval(kc_t, n_test, thr)
    return float(min(1.0, m * p_single))


def exact_one_split_power(
    n: int,
    p_true: float,
    m: int,
    mode: Mode = "strict_v262",
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> float:
    kc = k_crit(n, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    if kc is None:
        return 0.0
    return float(binom.sf(kc - 1, n, p_true))


def exact_two_split_power(
    n_cal: int,
    n_test: int,
    p_true: float,
    m: int,
    mode: Mode = "strict_v262",
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> float:
    """Exact conjunctive power Pr(pass cal) * Pr(pass test) under independent splits."""
    kc_c = k_crit(n_cal, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    kc_t = k_crit(n_test, m, mode=mode, thr=thr, alpha=alpha, min_n=min_n)
    if kc_c is None or kc_t is None:
        return 0.0
    return float(binom.sf(kc_c - 1, n_cal, p_true) * binom.sf(kc_t - 1, n_test, p_true))


def mde_two_split(
    n_cal: int,
    n_test: int,
    m: int,
    mode: Mode = "strict_v262",
    target_power: float = 0.80,
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> Optional[float]:
    for p in np.arange(thr + 0.005, 0.995, 0.0025):
        if exact_two_split_power(n_cal, n_test, float(p), m, mode, thr, alpha, min_n) >= target_power:
            return round(float(p), 4)
    return None


def solve_equivalence_null_n(
    p_hat: float,
    alpha_adj: float,
    thr: float = THR,
    eq_margin: float = 0.02,
    target_power: float = 0.80,
    max_n: int = 10_000,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Exact Clopper-Pearson upper-bound sample size solver for publishing a null:
      H_eq: CP_upper(k, n, alpha_adj) < thr - eq_margin.
    Returns (n_expected_pass, n_power_80) using exact binomial inversion.
    Returns (None, None) if p_hat >= thr - eq_margin (cannot prove equivalence below target).
    """
    target = thr - eq_margin
    if not np.isfinite(p_hat) or p_hat >= target - 1e-6 or p_hat < 0.0:
        return None, None

    def _max_k_passing(n: int) -> int:
        # Largest integer k in [0, n-1] with beta.ppf(1 - alpha_adj, k + 1, n - k) < target
        # Monotone increasing in k -> binary search
        lo, hi = 0, n - 1
        ans = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            ucb = float(beta.ppf(1.0 - alpha_adj, mid + 1, n - mid))
            if ucb < target:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    # Binary search / coarse-to-fine scan for exact n_expected_pass and n_power_80
    n_exp: Optional[int] = None
    n_p80: Optional[int] = None

    # Coarse step then refine
    step = 20
    coarse_exp = None
    coarse_p80 = None
    for n in range(MIN_CLEAN_N, max_n + 1, step):
        km = _max_k_passing(n)
        if km < 0:
            continue
        if coarse_exp is None and int(round(n * p_hat)) <= km:
            coarse_exp = n
        if coarse_p80 is None and float(binom.cdf(km, n, p_hat)) >= target_power:
            coarse_p80 = n
            break

    if coarse_exp is not None:
        for n in range(max(MIN_CLEAN_N, coarse_exp - step), coarse_exp + 1):
            km = _max_k_passing(n)
            if km >= 0 and int(round(n * p_hat)) <= km:
                n_exp = n
                break

    if coarse_p80 is not None:
        for n in range(max(MIN_CLEAN_N, coarse_p80 - step), coarse_p80 + 1):
            km = _max_k_passing(n)
            if km >= 0 and float(binom.cdf(km, n, p_hat)) >= target_power:
                n_p80 = n
                break

    return n_exp, n_p80


@dataclass
class GateVerdict:
    mode_used: Mode
    certified: bool
    cal_pass: bool
    test_pass: bool
    k_cal: int
    n_cal: int
    k_test: int
    n_test: int
    cal_p: float
    cal_lcb: float
    test_p: float
    test_lcb: float
    alpha_split: float
    reason: str


def evaluate_two_split(
    k_cal: int,
    n_cal: int,
    k_test: int,
    n_test: int,
    m: int,
    mode: Mode = "strict_v262",
    splits_independent: bool = False,
    cal_tie_rate: float = 0.0,
    test_tie_rate: float = 0.0,
    cal_net_lift: Optional[float] = None,
    test_net_lift: Optional[float] = None,
    max_tie_rate: float = MAX_TIE_RATE,
    min_net_lift: float = MIN_NET_LIFT,
    thr: float = THR,
    alpha: float = ALPHA,
    min_n: int = MIN_CLEAN_N,
) -> GateVerdict:
    effective_mode: Mode = mode
    notes = []

    # RT3 Interlock: default fail-closed if independence isn't proven
    if mode == "conjunctive" and not splits_independent:
        effective_mode = "strict_v262"
        notes.append("INTERLOCK_FALLBACK_v262")
    elif effective_mode == "conjunctive":
        notes.append("CONJUNCTIVE_REGIME_RISK_NOTE(rho>0_inflates_FWER)")

    a_s = per_split_alpha(m, alpha, effective_mode)

    # RT1/RT4 Floor on effective n
    if n_cal < min_n or n_test < min_n:
        notes.append(f"UNDERPOWERED_EFF_N(cal={n_cal},test={n_test}<{min_n})")
        return GateVerdict(
            mode_used=effective_mode, certified=False, cal_pass=False, test_pass=False,
            k_cal=int(k_cal), n_cal=int(n_cal), k_test=int(k_test), n_test=int(n_test),
            cal_p=1.0, cal_lcb=0.0, test_p=1.0, test_lcb=0.0, alpha_split=round(a_s, 6),
            reason=" | ".join(notes),
        )

    cal_p = exact_binom_pval(int(k_cal), int(n_cal), thr)
    cal_lcb = clopper_pearson_lcb(int(k_cal), int(n_cal), a_s)
    test_p = exact_binom_pval(int(k_test), int(n_test), thr)
    test_lcb = clopper_pearson_lcb(int(k_test), int(n_test), a_s)

    cal_pass = (cal_p <= a_s) and (cal_lcb >= thr)
    test_pass = (test_p <= a_s) and (test_lcb >= thr)
    stat_ok = cal_pass and test_pass

    # RT2 Overclaim Guard: block trivial net lift hidden behind high tie rates
    lift_blocked = False
    if max(cal_tie_rate, test_tie_rate) > max_tie_rate:
        if (cal_net_lift is not None and cal_net_lift < min_net_lift) or (
            test_net_lift is not None and test_net_lift < min_net_lift
        ):
            lift_blocked = True
            notes.append(f"BLOCKED_TIE_MIRAGE(tie>{max_tie_rate:.0%},lift<{min_net_lift:.1%})")

    certified = stat_ok and not lift_blocked
    if certified:
        notes.append("CERTIFIED")
    elif not stat_ok:
        notes.append("REJECTED_TEST" if cal_pass else "REJECTED_CAL")

    return GateVerdict(
        mode_used=effective_mode, certified=certified, cal_pass=cal_pass, test_pass=test_pass,
        k_cal=int(k_cal), n_cal=int(n_cal), k_test=int(k_test), n_test=int(n_test),
        cal_p=round(cal_p, 6), cal_lcb=round(cal_lcb, 4),
        test_p=round(test_p, 6), test_lcb=round(test_lcb, 4),
        alpha_split=round(a_s, 6),
        reason=" | ".join(notes),
    )
