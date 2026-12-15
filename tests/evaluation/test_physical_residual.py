"""TDD unit tests for the SSA physical-manifold residual anomaly detector."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.physics_anomaly import BuckConverter
from src.data.preprocessor import DataPreprocessor
from src.evaluation.baselines import BaseFeatureDetector
from src.evaluation.physical_residual import (
    DEFAULT_HEALTHY_BOUNDS,
    SSAFitResult,
    SSAManifoldResidualDetector,
    compute_matched_fpr_recall,
    evaluate_buck_ssa_response,
    evaluate_buck_ssa_with_jacobian,
    wilson_confidence_interval,
)


def _log_frequencies(n_points: int = 101) -> np.ndarray:
    return np.logspace(np.log10(100.0), np.log10(50_000.0), n_points, dtype=np.float64)


def _synth_polar_bode(converter: BuckConverter, frequencies: np.ndarray) -> np.ndarray:
    omega = 2.0 * np.pi * frequencies
    h = converter.transfer_function().frequency_response(omega)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_deg = np.rad2deg(np.angle(h))
    return np.stack([mag_db, phase_deg], axis=-1)


def _sample_healthy_converters(
    n_samples: int,
    seed: int = 42,
    load_range: tuple[float, float] = (0.50, 2.00),
) -> list[BuckConverter]:
    rng = np.random.default_rng(seed)
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)
    converters: list[BuckConverter] = []
    for _ in range(n_samples):
        c_m = rng.uniform(*DEFAULT_HEALTHY_BOUNDS["Cout"])
        rc_m = rng.uniform(*DEFAULT_HEALTHY_BOUNDS["Esr_C"])
        l_m = rng.uniform(*DEFAULT_HEALTHY_BOUNDS["Lout"])
        rl_m = rng.uniform(*DEFAULT_HEALTHY_BOUNDS["Esr_L"])
        rds_m = rng.uniform(*DEFAULT_HEALTHY_BOUNDS["Rds_1"])
        r_m = rng.uniform(*load_range)
        converters.append(
            base.scaled(
                capacitance=c_m,
                esr_cap=rc_m,
                inductance=l_m,
                esr_ind=rl_m,
                rds=rds_m,
                load=r_m,
            )
        )
    return converters


def test_fast_buck_ssa_matches_zpk_transfer_function():
    freqs = _log_frequencies()
    omega = 2.0 * np.pi * freqs
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    test_cases = [
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0.85, 1.80, 1.15, 1.30, 1.90, 0.50]),  # 2 ohm healthy
        np.array([1.15, 0.60, 0.85, 0.90, 1.20, 2.00]),  # 8 ohm healthy
        np.array([0.55, 5.00, 0.65, 4.00, 9.00, 1.50]),  # severe compound fault
    ]
    for mult in test_cases:
        conv = base.scaled(
            capacitance=float(mult[0]),
            esr_cap=float(mult[1]),
            inductance=float(mult[2]),
            esr_ind=float(mult[3]),
            rds=float(mult[4]),
            load=float(mult[5]),
        )
        h_ref = conv.transfer_function().frequency_response(omega)
        h_fast = evaluate_buck_ssa_response(mult, omega, base)
        rel_err = np.linalg.norm(h_fast - h_ref) / np.linalg.norm(h_ref)
        assert rel_err < 1e-12


def test_analytic_jacobian_matches_central_finite_differences():
    freqs = _log_frequencies()
    omega = 2.0 * np.pi * freqs
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)
    mult = np.array([0.92, 1.45, 1.08, 1.18, 1.60, 1.35], dtype=np.float64)

    h0, jac_analytic = evaluate_buck_ssa_with_jacobian(mult, omega, base)
    assert h0.shape == (len(freqs),)
    assert jac_analytic.shape == (len(freqs), 6)

    eps = 1e-6
    jac_fd = np.zeros_like(jac_analytic)
    for j in range(6):
        step = np.zeros(6, dtype=np.float64)
        step[j] = eps
        hp = evaluate_buck_ssa_response(mult + step, omega, base)
        hm = evaluate_buck_ssa_response(mult - step, omega, base)
        jac_fd[:, j] = (hp - hm) / (2.0 * eps)

    for j in range(6):
        denom = max(float(np.linalg.norm(jac_fd[:, j])), 1e-12)
        rel_err = float(np.linalg.norm(jac_analytic[:, j] - jac_fd[:, j])) / denom
        assert rel_err < 1e-7, f"Jacobian mismatch on param index {j}: {rel_err:.2e}"


def test_detector_inherits_base_and_requires_fit():
    freqs = _log_frequencies()
    det = SSAManifoldResidualDetector(frequencies=freqs)
    assert isinstance(det, BaseFeatureDetector)
    with pytest.raises(RuntimeError):
        det.score(np.zeros((2, len(freqs), 2), dtype=np.float64))


@pytest.mark.parametrize("weighting", ["healthy_rms", "uniform", "healthy_bin_std"])
def test_detector_separates_passive_faults_under_variable_load(weighting: str):
    freqs = _log_frequencies()
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    train_convs = _sample_healthy_converters(40, seed=10)
    val_convs = _sample_healthy_converters(25, seed=20)
    test_healthy_convs = _sample_healthy_converters(20, seed=30)

    train_polar = np.stack([_synth_polar_bode(c, freqs) for c in train_convs], axis=0)
    val_polar = np.stack([_synth_polar_bode(c, freqs) for c in val_convs], axis=0)
    test_healthy_polar = np.stack([_synth_polar_bode(c, freqs) for c in test_healthy_convs], axis=0)

    # Single-component faults across variable loads (2, 4, 8 ohm)
    fault_specs = [
        {"capacitance": 0.50, "load": 0.55},
        {"capacitance": 0.60, "load": 1.85},
        {"inductance": 0.55, "load": 0.60},
        {"inductance": 0.60, "load": 1.75},
        {"esr_cap": 5.00, "load": 0.50},
        {"esr_cap": 6.00, "load": 1.90},
        {"esr_ind": 3.50, "load": 0.55},
        {"esr_ind": 4.50, "load": 1.80},
    ]
    fault_polar = np.stack(
        [_synth_polar_bode(base.scaled(**spec), freqs) for spec in fault_specs],
        axis=0,
    )

    pre = DataPreprocessor(use_real_imag=True)
    train_x = pre.fit_transform(train_polar)
    val_x = pre.transform(val_polar)
    test_x = np.concatenate([pre.transform(test_healthy_polar), pre.transform(fault_polar)], axis=0)
    test_y = np.array([0] * len(test_healthy_polar) + [1] * len(fault_polar), dtype=int)

    det = SSAManifoldResidualDetector(
        frequencies=freqs,
        converter=base,
        preprocessor=pre,
        weighting=weighting,
    ).fit(train_x)

    # Exact SSA healthy sweeps should achieve near-zero fit residual
    healthy_scores = det.score(pre.transform(test_healthy_polar[:5]))
    assert np.all(healthy_scores < 1e-4)

    cal = det.calibrate_threshold(val_x, unsupervised_percentile=97.5)
    assert cal["mode"] == "unsupervised_percentile"
    metrics = det.evaluate(test_x, test_y)
    assert metrics["auc_roc"] > 0.95
    if weighting == "healthy_rms":
        # High-frequency ESR_C faults must be cleanly detected under frequency-balanced weighting
        fault_scores = det.score(pre.transform(fault_polar))
        assert float(np.min(fault_scores)) > float(np.max(healthy_scores)) * 10.0


def test_fit_details_respects_bounds_and_returns_metadata():
    freqs = _log_frequencies()
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)
    custom_bounds = dict(DEFAULT_HEALTHY_BOUNDS)
    custom_bounds["Rout"] = (0.625, 1.625)  # [2.5, 6.5] ohm

    train_convs = _sample_healthy_converters(15, seed=7, load_range=(0.625, 1.625))
    train_polar = np.stack([_synth_polar_bode(c, freqs) for c in train_convs], axis=0)
    pre = DataPreprocessor(use_real_imag=True)
    train_x = pre.fit_transform(train_polar)

    det = SSAManifoldResidualDetector(
        frequencies=freqs,
        converter=base,
        healthy_bounds=custom_bounds,
        preprocessor=pre,
        weighting="healthy_rms",
    ).fit(train_x)

    faulty_polar = _synth_polar_bode(base.scaled(esr_cap=6.0, load=2.0), freqs)[None, ...]
    details = det.score_with_details(pre.transform(faulty_polar))
    assert len(details) == 1
    res = details[0]
    assert isinstance(res, SSAFitResult)
    assert res.score > 0.0
    assert res.runtime_ms >= 0.0
    for name, (lo, hi) in custom_bounds.items():
        val = res.best_multipliers[name]
        assert lo - 1e-9 <= val <= hi + 1e-9


def test_wilson_ci_and_matched_fpr_recall():
    lo, hi = wilson_confidence_interval(k=90, n=100, alpha=0.05)
    assert 0.82 < lo < 0.90 < hi < 0.95
    lo0, hi0 = wilson_confidence_interval(k=0, n=0)
    assert np.isnan(lo0) and np.isnan(hi0)

    rng = np.random.default_rng(0)
    healthy_scores = rng.normal(0.0, 1.0, size=200)
    fault_scores = rng.normal(2.5, 0.8, size=100)
    res = compute_matched_fpr_recall(healthy_scores, fault_scores, target_fpr=0.05)
    assert 0.0 <= res["achieved_fpr"] <= 0.07
    assert res["recall"] > 0.70
    assert res["ci_low"] <= res["recall"] <= res["ci_high"]
