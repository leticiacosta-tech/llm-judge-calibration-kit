from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

Choice = Literal["A", "B", "TIE"]


@dataclass(frozen=True)
class CalibrationResult:
    raw_pass_rate: float
    corrected_pass_rate: float
    ci_low: float
    ci_high: float
    sensitivity: float
    specificity: float
    cohens_kappa: float


@dataclass(frozen=True)
class PairwiseTrial:
    """Single prompt evaluated in both (Slot1=A, Slot2=B) and swapped (Slot1=B, Slot2=A) orders."""

    choice_ab: Choice
    choice_ba: Choice
    len_a: int = 100
    len_b: int = 100


@dataclass(frozen=True)
class PairwiseBiasReport:
    total_pairs: int
    swap_consistency_rate: float
    slot1_preference: float
    position_bias: float
    verbosity_preference: float
    debiased_a_win_rate: float
    strict_a_win_rate: float


def _to_binary_array(values: Sequence[int], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain binary 0/1 labels")
    return arr


def cohens_kappa(human_gold: Sequence[int], judge_labels: Sequence[int]) -> float:
    h = _to_binary_array(human_gold, "human_gold")
    j = _to_binary_array(judge_labels, "judge_labels")
    if h.size != j.size:
        raise ValueError("human_gold and judge_labels must have equal length")

    p_obs = float(np.mean(h == j))
    p_h1 = float(np.mean(h))
    p_j1 = float(np.mean(j))
    p_exp = p_h1 * p_j1 + (1.0 - p_h1) * (1.0 - p_j1)

    if abs(1.0 - p_exp) < 1e-12:
        return 1.0 if p_obs == 1.0 else 0.0
    return float((p_obs - p_exp) / (1.0 - p_exp))


def calibrate_pass_rate(
    human_gold: Sequence[int],
    judge_on_gold: Sequence[int],
    judge_unlabeled: Sequence[int],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> CalibrationResult:
    """Corrects LLM-judge prevalence bias via Rogan-Gladen with stratified bootstrap CIs."""
    h = _to_binary_array(human_gold, "human_gold")
    j_gold = _to_binary_array(judge_on_gold, "judge_on_gold")
    j_unl = _to_binary_array(judge_unlabeled, "judge_unlabeled")

    if h.size != j_gold.size:
        raise ValueError("human_gold and judge_on_gold must have the same length")

    pos_mask = h == 1
    neg_mask = h == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise ValueError("human_gold calibration split must include both 0 and 1 classes")

    q1 = float(np.mean(j_gold[pos_mask]))          # Sensitivity (TPR)
    q0 = float(1.0 - np.mean(j_gold[neg_mask]))    # Specificity (TNR)
    youden_j = q1 + q0 - 1.0
    if youden_j <= 1e-6:
        raise ValueError("Judge is uninformative or inverted (sensitivity + specificity <= 1)")

    p_raw = float(np.mean(j_unl))
    corrected = float(np.clip((p_raw + q0 - 1.0) / youden_j, 0.0, 1.0))
    kappa = cohens_kappa(h, j_gold)

    rng = np.random.default_rng(seed)
    pos_scores = j_gold[pos_mask]
    neg_scores = j_gold[neg_mask]

    boot_pos = pos_scores[rng.integers(0, pos_scores.size, size=(n_bootstrap, pos_scores.size))]
    boot_neg = neg_scores[rng.integers(0, neg_scores.size, size=(n_bootstrap, neg_scores.size))]
    boot_unl = j_unl[rng.integers(0, j_unl.size, size=(n_bootstrap, j_unl.size))]

    q1_b = boot_pos.mean(axis=1)
    q0_b = 1.0 - boot_neg.mean(axis=1)
    p_raw_b = boot_unl.mean(axis=1)

    denom = q1_b + q0_b - 1.0
    valid = denom > 1e-6
    safe_denom = np.where(valid, denom, 1.0)
    boot_est = np.where(
        valid,
        np.clip((p_raw_b + q0_b - 1.0) / safe_denom, 0.0, 1.0),
        corrected,
    )

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_est, alpha / 2.0))
    ci_high = float(np.quantile(boot_est, 1.0 - alpha / 2.0))

    return CalibrationResult(
        raw_pass_rate=round(p_raw, 6),
        corrected_pass_rate=round(corrected, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        sensitivity=round(q1, 6),
        specificity=round(q0, 6),
        cohens_kappa=round(kappa, 6),
    )


def audit_pairwise_swaps(trials: Sequence[PairwiseTrial]) -> PairwiseBiasReport:
    if not trials:
        raise ValueError("trials must be non-empty")

    n = len(trials)
    consistent = 0
    strict_a_wins = 0
    a_points = 0.0
    slot1_wins = 0
    slot2_wins = 0
    longer_wins = 0
    decisive_unequal_len = 0

    for t in trials:
        if t.choice_ab == t.choice_ba:
            consistent += 1
        if t.choice_ab == "A" and t.choice_ba == "A":
            strict_a_wins += 1

        # Swap-averaged points for Model A across both orders
        for choice in (t.choice_ab, t.choice_ba):
            if choice == "A":
                a_points += 1.0
            elif choice == "TIE":
                a_points += 0.5

            if t.len_a != t.len_b and choice != "TIE":
                decisive_unequal_len += 1
                if (choice == "A" and t.len_a > t.len_b) or (
                    choice == "B" and t.len_b > t.len_a
                ):
                    longer_wins += 1

        # Slot 1 is A in (A,B) and B in (B,A)
        if t.choice_ab == "A":
            slot1_wins += 1
        elif t.choice_ab == "B":
            slot2_wins += 1

        if t.choice_ba == "B":
            slot1_wins += 1
        elif t.choice_ba == "A":
            slot2_wins += 1

    decisive_slots = slot1_wins + slot2_wins
    slot1_pref = (slot1_wins / decisive_slots) if decisive_slots > 0 else 0.5
    verbosity_pref = (
        (longer_wins / decisive_unequal_len) if decisive_unequal_len > 0 else 0.5
    )

    return PairwiseBiasReport(
        total_pairs=n,
        swap_consistency_rate=round(consistent / n, 6),
        slot1_preference=round(slot1_pref, 6),
        position_bias=round(slot1_pref - 0.5, 6),
        verbosity_preference=round(verbosity_pref, 6),
        debiased_a_win_rate=round(a_points / (2.0 * n), 6),
        strict_a_win_rate=round(strict_a_wins / n, 6),
    )
