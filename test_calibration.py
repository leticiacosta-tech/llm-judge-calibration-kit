from __future__ import annotations

import pytest

from calibration import (
    PairwiseTrial,
    audit_pairwise_swaps,
    calibrate_pass_rate,
    cohens_kappa,
)


def test_rogan_gladen_corrects_inflated_generous_judge() -> None:
    # Calibration set: 100 true positives, 100 true negatives
    human_gold = [1] * 100 + [0] * 100
    # Judge has 90% sensitivity (90/100) and 60% specificity (40 false positives out of 100)
    judge_on_gold = ([1] * 90 + [0] * 10) + ([1] * 40 + [0] * 60)

    # On an unlabeled benchmark with 50% true pass rate, raw judge reports 0.5*0.9 + 0.5*0.4 = 65%
    judge_unlabeled = [1] * 650 + [0] * 350

    res = calibrate_pass_rate(
        human_gold=human_gold,
        judge_on_gold=judge_on_gold,
        judge_unlabeled=judge_unlabeled,
        n_bootstrap=1000,
        seed=7,
    )
    assert res.raw_pass_rate == pytest.approx(0.65)
    assert res.sensitivity == pytest.approx(0.90)
    assert res.specificity == pytest.approx(0.60)
    assert res.corrected_pass_rate == pytest.approx(0.50)
    assert res.ci_low < 0.50 < res.ci_high
    assert res.cohens_kappa == pytest.approx(0.50)


def test_cohens_kappa_perfect_chance_and_inverted() -> None:
    gold = [1, 1, 0, 0]
    assert cohens_kappa(gold, [1, 1, 0, 0]) == pytest.approx(1.0)
    assert cohens_kappa(gold, [1, 0, 1, 0]) == pytest.approx(0.0)
    assert cohens_kappa(gold, [0, 0, 1, 1]) == pytest.approx(-1.0)


def test_uninformative_judge_raises_value_error() -> None:
    human_gold = [1] * 20 + [0] * 20
    # Sensitivity 0.40 + Specificity 0.50 = 0.90 <= 1.0 -> worse than random coin flip
    broken_judge = ([1] * 8 + [0] * 12) + ([1] * 10 + [0] * 10)
    with pytest.raises(ValueError, match="uninformative"):
        calibrate_pass_rate(human_gold, broken_judge, [1, 0, 1, 1])


def test_pairwise_position_bias_vs_genuine_model_superiority() -> None:
    # Unbiased judge: Model A wins 3/4 consistently in both slots; position bias must be 0.0
    unbiased_trials = [
        PairwiseTrial(choice_ab="A", choice_ba="A", len_a=120, len_b=150),
        PairwiseTrial(choice_ab="A", choice_ba="A", len_a=180, len_b=110),
        PairwiseTrial(choice_ab="A", choice_ba="A", len_a=90, len_b=130),
        PairwiseTrial(choice_ab="B", choice_ba="B", len_a=140, len_b=100),
    ]
    clean_report = audit_pairwise_swaps(unbiased_trials)
    assert clean_report.swap_consistency_rate == 1.0
    assert clean_report.position_bias == 0.0
    assert clean_report.debiased_a_win_rate == 0.75
    assert clean_report.strict_a_win_rate == 0.75

    # Primacy-biased judge: always picks whichever response sits in Slot 1
    slot1_biased_trials = [
        PairwiseTrial(choice_ab="A", choice_ba="B"),
        PairwiseTrial(choice_ab="A", choice_ba="B"),
        PairwiseTrial(choice_ab="A", choice_ba="B"),
    ]
    biased_report = audit_pairwise_swaps(slot1_biased_trials)
    assert biased_report.swap_consistency_rate == 0.0
    assert biased_report.slot1_preference == 1.0
    assert biased_report.position_bias == 0.5
    assert biased_report.debiased_a_win_rate == 0.5
    assert biased_report.strict_a_win_rate == 0.0


def test_pairwise_verbosity_bias_detection() -> None:
    verbose_trials = [
        PairwiseTrial(choice_ab="A", choice_ba="A", len_a=320, len_b=95),
        PairwiseTrial(choice_ab="B", choice_ba="B", len_a=80, len_b=290),
        PairwiseTrial(choice_ab="A", choice_ba="A", len_a=410, len_b=120),
    ]
    report = audit_pairwise_swaps(verbose_trials)
    assert report.verbosity_preference == 1.0
