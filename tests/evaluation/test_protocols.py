"""TDD unit tests for unified evaluation and frozen vs recalibrated noise protocols."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.baselines import MahalanobisDetector, PCAReconstructionDetector
from src.evaluation.protocols import (
    evaluate_detector_scores,
    evaluate_feature_detector_noise_pair,
    select_pca_rank_unsupervised,
)


def test_select_pca_rank_unsupervised_uses_only_healthy_variance():
    rng = np.random.default_rng(7)
    # Create data lying mainly in a 4-D subspace + tiny noise
    latent = rng.normal(0.0, 1.0, size=(120, 4))
    basis = rng.normal(0.0, 1.0, size=(4, 40))
    X = latent @ basis + rng.normal(0.0, 1e-3, size=(120, 40))
    X_tensor = X.reshape(120, 20, 2)

    rank99 = select_pca_rank_unsupervised(X_tensor, variance_threshold=0.99)
    rank995 = select_pca_rank_unsupervised(X_tensor, variance_threshold=0.995)
    assert rank99 == 4
    assert rank995 == 4


def test_evaluate_detector_scores_reports_fp_fpr_cis_and_matched_fpr():
    val_norm = np.linspace(0.0, 1.0, 100)
    # 50 healthy test samples (2 exceed p97.5 ~ 0.975) + 50 fault samples (45 exceed)
    test_healthy = np.linspace(0.0, 0.99, 50)
    test_fault = np.concatenate([np.full(5, 0.5), np.full(45, 2.0)])
    test_scores = np.concatenate([test_healthy, test_fault])
    test_labels = np.array([0] * 50 + [1] * 50, dtype=int)
    test_vars = [{"Cout": 0.0}] * 50 + [{"Cout": -50.0}] * 25 + [{"Cout": -50.0, "Esr_C": 300.0}] * 25

    res = evaluate_detector_scores(
        val_norm_scores=val_norm,
        test_scores=test_scores,
        test_labels=test_labels,
        test_variations=test_vars,
    )
    assert res["n_test_healthy"] == 50
    assert res["n_test_fault"] == 50
    assert res["fp_p975"] == int(np.sum(test_healthy > np.percentile(val_norm, 97.5)))
    assert 0.0 <= res["fpr_p975"] <= 1.0
    assert res["fpr_p975_ci_low"] <= res["fpr_p975"] <= res["fpr_p975_ci_high"]
    assert res["n_cout_single"] == 25
    assert res["n_multi_fault"] == 25
    assert res["recall_cout_single"] == pytest.approx(20.0 / 25.0)
    assert res["recall_multi_fault"] == pytest.approx(1.0)
    assert "matched_fpr05_recall" in res
    assert "matched_fpr025_recall" in res


def test_frozen_vs_recalibrated_protocol_distinguishes_threshold_adaptation():
    rng = np.random.default_rng(12)
    train_clean = rng.normal(0.0, 0.1, size=(100, 16, 2))
    val_clean = rng.normal(0.0, 0.1, size=(60, 16, 2))
    test_healthy_clean = rng.normal(0.0, 0.1, size=(50, 16, 2))
    test_fault_clean = rng.normal(1.0, 0.2, size=(50, 16, 2))
    test_clean = np.concatenate([test_healthy_clean, test_fault_clean], axis=0)
    test_y = np.array([0] * 50 + [1] * 50, dtype=int)
    test_vars = [{"Cout": 0.0}] * 50 + [{"Esr_C": 350.0}] * 50

    # Inject strong additive noise at test/val time
    noise_val = val_clean + rng.normal(0.0, 0.4, size=val_clean.shape)
    noise_test = test_clean + rng.normal(0.0, 0.4, size=test_clean.shape)

    det = PCAReconstructionDetector(n_components=4, seed=0).fit(train_clean)
    pair = evaluate_feature_detector_noise_pair(
        detector=det,
        val_clean=val_clean,
        val_noisy=noise_val,
        test_noisy=noise_test,
        test_labels=test_y,
        test_variations=test_vars,
    )
    assert "frozen" in pair and "recalibrated" in pair
    # Under strong noise, frozen clean threshold must be much smaller than recalibrated threshold
    assert pair["frozen"]["threshold_p975"] < pair["recalibrated"]["threshold_p975"]
    # Frozen threshold should trigger far more false positives on noisy healthy data
    assert pair["frozen"]["fp_p975"] > pair["recalibrated"]["fp_p975"]
    # Threshold-free ranking metrics must be identical since the scoring function is identical
    assert pair["frozen"]["auc_roc"] == pytest.approx(pair["recalibrated"]["auc_roc"])
    assert pair["frozen"]["auc_pr_pi05"] == pytest.approx(pair["recalibrated"]["auc_pr_pi05"])

    # Also verify works cleanly with MahalanobisDetector
    maha = MahalanobisDetector(ridge=None).fit(train_clean)
    pair_m = evaluate_feature_detector_noise_pair(
        detector=maha,
        val_clean=val_clean,
        val_noisy=noise_val,
        test_noisy=noise_test,
        test_labels=test_y,
        test_variations=test_vars,
    )
    assert pair_m["frozen"]["threshold_p975"] < pair_m["recalibrated"]["threshold_p975"]
