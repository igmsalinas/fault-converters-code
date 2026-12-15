"""Unified zero-anomaly-label evaluation and frozen vs. recalibrated noise protocols.

Provides leak-free evaluation metrics (including false-alarm counts, Wilson
confidence intervals over physical states, per-mode isolated vs. compound recall,
and matched-FPR recall) and cleanly separates frozen-calibration noise shift from
matched noise recalibration.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA

from ..inference.scoring import EmbeddingAnomalyScorer
from .baselines import BaseFeatureDetector
from .fault_analysis import (
    DEFAULT_ANOMALY_PCT_BANDS,
    compute_per_fault_recall,
    compute_prevalence_adjusted_prauc,
)
from .metrics import compute_classification_metrics
from .physical_residual import compute_matched_fpr_recall, wilson_confidence_interval

ACTIVE_FIVE_COMPONENTS: Tuple[str, ...] = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1")
PASSIVE_FOUR_COMPONENTS: Tuple[str, ...] = ("Cout", "Esr_C", "Lout", "Esr_L")


def select_pca_rank_unsupervised(
    train_data: np.ndarray,
    variance_threshold: float = 0.99,
    min_components: int = 1,
) -> int:
    """Select PCA rank strictly from healthy training cumulative explained variance."""
    X = BaseFeatureDetector._flatten(train_data)
    if X.shape[0] < 2:
        raise ValueError("Need at least 2 healthy samples to select PCA rank")
    if not (0.0 < variance_threshold < 1.0):
        raise ValueError("variance_threshold must lie strictly in (0, 1)")
    max_rank = min(X.shape[0], X.shape[1])
    pca = PCA(n_components=max_rank, random_state=42).fit(X)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    idx = int(np.searchsorted(cum_var, variance_threshold, side="left"))
    rank = min(max(idx + 1, int(min_components)), max_rank)
    return rank


def evaluate_detector_scores(
    val_norm_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_variations: Sequence[Mapping[str, float]],
    bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute comprehensive zero-label anomaly detection metrics from continuous scores.

    Args:
        val_norm_scores: Continuous anomaly scores on healthy validation sweeps.
        test_scores: Continuous anomaly scores on held-out test sweeps.
        test_labels: Binary ground-truth test labels (0 = healthy, 1 = faulty).
        test_variations: Per-test-sample component percent deviations ``(m - 1) * 100``.
        bands: Optional anomalous percent-deviation bands for per-mode disaggregation.
        threshold_override: Optional pre-frozen p97.5 threshold (uses ``percentile(val_norm, 97.5)``
            when omitted).
    """
    s_val = np.asarray(val_norm_scores, dtype=np.float64)
    s_te = np.asarray(test_scores, dtype=np.float64)
    y_te = np.asarray(test_labels, dtype=int)
    if s_te.shape[0] != y_te.shape[0] or s_te.shape[0] != len(test_variations):
        raise ValueError("test_scores, test_labels, and test_variations must align in length")

    th975 = (
        float(threshold_override)
        if threshold_override is not None
        else float(np.percentile(s_val, 97.5))
    )
    th95 = float(np.percentile(s_val, 95.0))

    preds975 = (s_te > th975).astype(int)
    preds95 = (s_te > th95).astype(int)

    cm975 = compute_classification_metrics(predictions=preds975, labels=y_te, scores=s_te)
    cm95 = compute_classification_metrics(predictions=preds95, labels=y_te, scores=s_te)

    healthy_mask = y_te == 0
    fault_mask = y_te == 1
    n_healthy = int(healthy_mask.sum())
    n_fault = int(fault_mask.sum())

    fp975 = int(np.sum(preds975[healthy_mask] == 1))
    fp95 = int(np.sum(preds95[healthy_mask] == 1))
    fpr975 = fp975 / float(n_healthy) if n_healthy > 0 else float("nan")
    fpr95 = fp95 / float(n_healthy) if n_healthy > 0 else float("nan")
    fpr975_lo, fpr975_hi = wilson_confidence_interval(fp975, n_healthy)

    # Prevalence-adjusted AP (requires both classes)
    if n_healthy > 0 and n_fault > 0:
        ap05 = compute_prevalence_adjusted_prauc(y_te, s_te, 0.05)
        ap10 = compute_prevalence_adjusted_prauc(y_te, s_te, 0.10)
        mfpr025 = compute_matched_fpr_recall(s_te[healthy_mask], s_te[fault_mask], target_fpr=0.025)
        mfpr05 = compute_matched_fpr_recall(s_te[healthy_mask], s_te[fault_mask], target_fpr=0.05)
    else:
        ap05 = float("nan")
        ap10 = float("nan")
        mfpr025 = {"recall": float("nan"), "achieved_fpr": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        mfpr05 = {"recall": float("nan"), "achieved_fpr": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    spec = bands or DEFAULT_ANOMALY_PCT_BANDS
    pfr = compute_per_fault_recall(preds975, test_variations, bands=spec)

    # Pooled isolated passive single-fault recall
    tol = 1e-3
    passive_single_mask = np.zeros(len(test_variations), dtype=bool)
    for idx, v in enumerate(test_variations):
        act = [c for c, (lo, hi) in spec.items() if (lo - tol) <= float(v.get(c, 0.0)) <= (hi + tol)]
        if len(act) == 1 and act[0] in PASSIVE_FOUR_COMPONENTS:
            passive_single_mask[idx] = True

    out: Dict[str, Any] = {
        "n_test_healthy": n_healthy,
        "n_test_fault": n_fault,
        "threshold_p975": th975,
        "threshold_p95": th95,
        "zero_p975_f1": float(cm975.f1),
        "zero_p975_precision": float(cm975.precision),
        "zero_p975_recall": float(cm975.recall),
        "fp_p975": fp975,
        "fpr_p975": float(fpr975),
        "fpr_p975_ci_low": fpr975_lo,
        "fpr_p975_ci_high": fpr975_hi,
        "zero_p95_f1": float(cm95.f1),
        "zero_p95_precision": float(cm95.precision),
        "zero_p95_recall": float(cm95.recall),
        "fp_p95": fp95,
        "fpr_p95": float(fpr95),
        "auc_roc": float(cm975.auc_roc),
        "auc_pr_test": float(cm975.auc_pr),
        "auc_pr_pi10": float(ap10),
        "auc_pr_pi05": float(ap05),
        "matched_fpr025_recall": float(mfpr025["recall"]),
        "matched_fpr025_achieved_fpr": float(mfpr025["achieved_fpr"]),
        "matched_fpr05_recall": float(mfpr05["recall"]),
        "matched_fpr05_achieved_fpr": float(mfpr05["achieved_fpr"]),
        "n_passive_single": int(passive_single_mask.sum()),
        "recall_passive_single": (
            float(preds975[passive_single_mask].mean()) if passive_single_mask.any() else float("nan")
        ),
    }

    comp_key_map = {
        "Cout": "cout",
        "Esr_C": "esrc",
        "Lout": "lout",
        "Esr_L": "esrl",
        "Rds_1": "rds1",
    }
    for comp, short in comp_key_map.items():
        n_s = int(pfr[comp]["n_single"])
        rec_s = float(pfr[comp]["recall_single"])
        k_s = int(round(rec_s * n_s)) if n_s > 0 and not np.isnan(rec_s) else 0
        ci_lo, ci_hi = wilson_confidence_interval(k_s, n_s)
        out[f"n_{short}_single"] = n_s
        out[f"recall_{short}_single"] = rec_s
        out[f"recall_{short}_single_ci_low"] = ci_lo
        out[f"recall_{short}_single_ci_high"] = ci_hi

    n_multi = int(pfr["multi_fault"]["n_any"])
    rec_multi = float(pfr["multi_fault"]["recall_any"])
    k_multi = int(round(rec_multi * n_multi)) if n_multi > 0 and not np.isnan(rec_multi) else 0
    m_lo, m_hi = wilson_confidence_interval(k_multi, n_multi)
    out["n_multi_fault"] = n_multi
    out["recall_multi_fault"] = rec_multi
    out["recall_multi_fault_ci_low"] = m_lo
    out["recall_multi_fault_ci_high"] = m_hi
    return out


def evaluate_feature_detector_noise_pair(
    detector: BaseFeatureDetector,
    val_clean: np.ndarray,
    val_noisy: np.ndarray,
    test_noisy: np.ndarray,
    test_labels: np.ndarray,
    test_variations: Sequence[Mapping[str, float]],
    val_clean_scores: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate a clean-fitted feature detector under frozen vs. recalibrated noise protocols."""
    s_val_clean = (
        np.asarray(val_clean_scores, dtype=np.float64)
        if val_clean_scores is not None
        else detector.score(val_clean)
    )
    s_val_noisy = detector.score(val_noisy)
    s_te_noisy = detector.score(test_noisy)
    return {
        "frozen": evaluate_detector_scores(
            s_val_clean, s_te_noisy, test_labels, test_variations
        ),
        "recalibrated": evaluate_detector_scores(
            s_val_noisy, s_te_noisy, test_labels, test_variations
        ),
    }


def evaluate_embedding_model_noise_pair(
    embed_fn: Callable[[np.ndarray], np.ndarray],
    train_clean_emb: np.ndarray,
    val_clean_emb: np.ndarray,
    train_noisy: np.ndarray,
    val_noisy: np.ndarray,
    test_noisy: np.ndarray,
    test_labels: np.ndarray,
    test_variations: Sequence[Mapping[str, float]],
    k: int = 5,
    normalize: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate a clean-trained embedding detector under frozen vs. recalibrated noise.

    - ``frozen``: Uses the clean healthy reference bank ``train_clean_emb`` and clean
      healthy validation threshold ``p97.5(score(val_clean_emb))`` on noisy test embeddings.
    - ``recalibrated``: Rebuilds the k-NN reference bank from noisy healthy training
      sweeps and recalibrates ``p97.5`` on noisy healthy validation sweeps.
    """
    te_noisy_emb = embed_fn(test_noisy)

    # Frozen reference bank + frozen threshold
    scorer_frozen = EmbeddingAnomalyScorer(
        train_clean_emb, method="knn", k=k, normalize=normalize
    )
    s_val_frozen = scorer_frozen.score(val_clean_emb)
    s_te_frozen = scorer_frozen.score(te_noisy_emb)

    # Recalibrated reference bank + recalibrated threshold
    tr_noisy_emb = embed_fn(train_noisy)
    val_noisy_emb = embed_fn(val_noisy)
    scorer_recal = EmbeddingAnomalyScorer(
        tr_noisy_emb, method="knn", k=k, normalize=normalize
    )
    s_val_recal = scorer_recal.score(val_noisy_emb)
    s_te_recal = scorer_recal.score(te_noisy_emb)

    return {
        "frozen": evaluate_detector_scores(
            s_val_frozen, s_te_frozen, test_labels, test_variations
        ),
        "recalibrated": evaluate_detector_scores(
            s_val_recal, s_te_recal, test_labels, test_variations
        ),
    }
