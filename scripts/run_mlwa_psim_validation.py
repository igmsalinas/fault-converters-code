#!/usr/bin/env python3
"""MLWA PSIM 2026 Validation Suite: Paired Ratio Audit, Independent Cohort, & Unseen-Load Holdout.

Executes three complementary switched-PSIM validation studies:
1. Paired Healthy-Fault Ratio Fidelity Audit (`dataset_03_paired_ratio_audit`):
   Measures exact complex L2 discrepancy of the nominal-load SSA ratio
   `H_healthy(R) * Gamma(4 ohm)` vs true switched PSIM `H_fault(R)` across
   2, 4, and 8 ohm, 5 anchor units, 5 fault modes, and 3 severities (plus
   nominal `Cout=0.70`), and correlates ratio error with frozen-detector recall.
2. Independent Frozen-Detector Cohort & Intermediate Severities (`dataset_03_independent`):
   Evaluates frozen `dataset_02` models (10-seed `CARLA-Transformer SSA`,
   `Ledoit-Wolf`, zero-label `PCA var99`, retrospective `PCA d=8`, and bounded
   `SSAManifoldResidualDetector` uniform / healthy_rms) on fresh healthy sweeps
   (n=200), unseen intermediate guard-band single faults (n=150), fresh in-band
   single faults (n=150), and extended unseen light-load sweeps (8..10 ohm, n=60),
   both clean and under 0.15 dB / 0.75 deg FRA jitter (frozen & recalibrated).
3. Strict Unseen-Load Holdout Retraining (`load_holdout_study`):
   Reserves operating-load intervals from design (Extrapolation: train on
   [2.5, 6.5] ohm, test on unseen [2.0, 2.5) U (6.5, 8.0] ohm and [8.0, 10.0] ohm;
   Interpolation: train on [2.0, 3.5) U (5.5, 8.0] ohm, test on unseen
   [3.5, 5.5] ohm), retrains 5 paired seeds of `CARLA-Transformer (SSA)` and
   `(Heuristic)` plus `Ledoit-Wolf`, zero-label `PCA`, and `SSA Residual`, and
   compares all detectors on the exact same unseen-load physical states (clean
   and 0.15 dB / 0.75 deg noisy).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import keras
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_dataset02_extended_study import _agg
from scripts.run_dataset02_mlwa_benchmark import (
    _get_embeddings_batched,
    _write_csv,
    prepare_or_load_stratified_dataset02,
)
from scripts.run_mlwa_revision_controls import SEEDS_10, _load_frozen_ssa_transformers
from src.data.cohort_designer import ACTIVE_FAULT_FIVE, COMPONENTS_SIX
from src.data.loader import load_simulation_file
from src.data.physics_anomaly import BuckConverter
from src.data.preprocessor import DataPreprocessor
from src.evaluation.baselines import MahalanobisDetector, PCAReconstructionDetector
from src.evaluation.fault_analysis import (
    compute_prevalence_adjusted_prauc,
    inject_fra_measurement_noise,
)
from src.evaluation.physical_residual import (
    DEFAULT_HEALTHY_BOUNDS,
    SSAManifoldResidualDetector,
    compute_matched_fpr_recall,
    wilson_confidence_interval,
)
from src.evaluation.protocols import (
    evaluate_detector_scores,
    select_pca_rank_unsupervised,
)
from src.evaluation.ratio_audit import (
    DEFAULT_AUDIT_BANDS_HZ,
    compute_paired_ratio_discrepancy,
)
from src.inference.scoring import EmbeddingAnomalyScorer
from src.models.contrastive_ae import ContrastiveAutoencoder
from src.training.carla_trainer import CARLAConfig, CARLATrainer

SEEDS_5 = list(range(200042, 200047))


def _polar_to_complex(polar_bode: np.ndarray) -> np.ndarray:
    mag = np.power(10.0, polar_bode[..., 0] / 20.0)
    phase_rad = np.deg2rad(polar_bode[..., 1])
    return mag * (np.cos(phase_rad) + 1j * np.sin(phase_rad))


def _load_cohort_with_metadata(
    cohort_dir: Path,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    meta_path = cohort_dir / "cohort_metadata.csv"
    txts_dir = cohort_dir / "txts"
    rows: List[Dict[str, Any]] = []
    sweeps: List[np.ndarray] = []
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            fpath = txts_dir / r["filename"]
            if not fpath.exists():
                raise FileNotFoundError(f"Missing PSIM sweep: {fpath}")
            arr, _ = load_simulation_file(fpath)
            rows.append(r)
            sweeps.append(np.asarray(arr, dtype=np.float64))
    return rows, np.stack(sweeps, axis=0)


def _row_to_variations(row: Dict[str, Any]) -> Dict[str, float]:
    return {c: (float(row[c]) - 1.0) * 100.0 for c in COMPONENTS_SIX}


def _row_to_mults(row: Dict[str, Any]) -> Dict[str, float]:
    return {c: float(row[c]) for c in COMPONENTS_SIX}


def _train_or_load_holdout_transformer(
    arch_cfg: Dict[str, Any],
    seed: int,
    run_dir: Path,
    train_x: np.ndarray,
    val_x: np.ndarray,
    frequencies: np.ndarray,
    preprocessor: DataPreprocessor,
    use_physics: bool,
    converter_spec: BuckConverter,
    epochs: int = 150,
) -> ContrastiveAutoencoder:
    best_ckpt = run_dir / "checkpoints" / "best"
    final_ckpt = run_dir / "checkpoints" / "final"
    if (best_ckpt / "autoencoder.weights.h5").exists() and (final_ckpt / "autoencoder.weights.h5").exists():
        return ContrastiveAutoencoder.load(str(best_ckpt), config=arch_cfg)

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    batch_size = min(64, max(16, len(train_x) // 3))
    cfg = CARLAConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=float(arch_cfg["learning_rate"]),
        reconstruction_weight=float(arch_cfg["reconstruction_weight"]),
        contrastive_weight=float(arch_cfg["contrastive_weight"]),
        temperature=float(arch_cfg["temperature"]),
        anomaly_ratio=1.0,
        seed=seed,
        use_physics_anomalies=use_physics,
        resume_from_latest=False,
        scoring_method="knn",
        k_neighbors=5,
        adapt_load=False,
        strict_margin=False,
        checkpoint_dir=str(run_dir / "checkpoints"),
        log_dir=str(run_dir / "logs"),
        early_stopping=True,
        patience=25,
        save_best_only=True,
    )
    trainer = CARLATrainer(
        cfg, experiment_name=f"holdout_{'ssa' if use_physics else 'heur'}_{seed}"
    )
    trainer.create_model(
        input_shape=tuple(train_x.shape[1:]),
        latent_dim=int(arch_cfg["latent_dim"]),
        projection_dim=int(arch_cfg["projection_dim"]),
        encoder_type=str(arch_cfg["encoder_type"]),
        encoder_filters=arch_cfg["encoder_filters"],
        encoder_units=arch_cfg.get("encoder_units", [512, 256, 128]),
        kernel_size=int(arch_cfg["kernel_size"]),
        num_heads=int(arch_cfg["num_heads"]),
        dropout_rate=float(arch_cfg["dropout_rate"]),
    )
    if use_physics:
        trainer.set_physics_context(
            frequencies=frequencies,
            scaler=preprocessor.scaler,
            use_real_imag=preprocessor.use_real_imag,
            converter_spec=converter_spec,
        )
    trainer.setup_training()
    trainer.train(train_x, val_x, verbose=0)
    return ContrastiveAutoencoder.load(str(best_ckpt), config=arch_cfg)


def _score_frozen_detectors(
    X_std: np.ndarray,
    frozen_classical: Dict[str, Tuple[Any, float, np.ndarray]],
    ssa_models: List[ContrastiveAutoencoder],
    tf_frozen_scorers: List[Tuple[EmbeddingAnomalyScorer, float, np.ndarray]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, (det, th975, _) in frozen_classical.items():
        s = det.score(X_std)
        out[key] = {"scores": s, "preds": (s > th975).astype(int), "threshold": th975}

    tf_scores_list: List[np.ndarray] = []
    tf_preds_list: List[np.ndarray] = []
    for mdl, (scorer, th975, _) in zip(ssa_models, tf_frozen_scorers):
        emb = _get_embeddings_batched(mdl, X_std, key="projection")
        s = scorer.score(emb)
        tf_scores_list.append(s)
        tf_preds_list.append((s > th975).astype(int))
    out["carla_transformer_ssa"] = {
        "scores_per_seed": tf_scores_list,
        "preds_per_seed": tf_preds_list,
        "mean_score": np.mean(np.stack(tf_scores_list, axis=0), axis=0),
        "mean_detect_rate": np.mean(np.stack(tf_preds_list, axis=0), axis=0),
    }
    return out


# =============================================================================
# 1. Paired Healthy-Fault Ratio Audit (`dataset_03_paired_ratio_audit`)
# =============================================================================
def run_paired_ratio_audit(
    cohort_dir: Path,
    frequencies: np.ndarray,
    preprocessor: DataPreprocessor,
    ssa_spec: BuckConverter,
    frozen_classical: Dict[str, Tuple[Any, float, np.ndarray]],
    ssa_models: List[ContrastiveAutoencoder],
    tf_frozen_scorers: List[Tuple[EmbeddingAnomalyScorer, float, np.ndarray]],
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n=== [5A] Paired Healthy-Fault Ratio Fidelity Audit (PSIM 2026) ===")
    rows, raw_polar = _load_cohort_with_metadata(cohort_dir)
    h_complex = _polar_to_complex(raw_polar)
    X_std = preprocessor.transform(raw_polar)

    det_res = _score_frozen_detectors(X_std, frozen_classical, ssa_models, tf_frozen_scorers)

    anchor_idx_by_group = {
        r["pair_group"]: i for i, r in enumerate(rows) if r["role"] == "anchor"
    }

    pair_records: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        if r["role"] != "paired_fault":
            continue
        anc_i = anchor_idx_by_group[r["pair_group"]]
        anc_mults = _row_to_mults(rows[anc_i])
        f_comp = r["fault_component"]
        f_nom_mult = float(r["nominal_relative_multiplier"])

        disc = compute_paired_ratio_discrepancy(
            h_healthy=h_complex[anc_i],
            h_fault=h_complex[i],
            frequencies=frequencies,
            base_converter=ssa_spec,
            anchor_multipliers=anc_mults,
            fault_component=f_comp,
            fault_nominal_multiplier=f_nom_mult,
        )

        rec: Dict[str, Any] = {
            "filename": r["filename"],
            "pair_group": r["pair_group"],
            "unit_tag": r["unit_tag"],
            "is_nominal_unit": int(r["unit_tag"] == "nominal"),
            "load_ohm": float(r["load_ohm"]),
            "fault_component": f_comp,
            "severity_tier": r["severity_tier"],
            **disc,
            "tf_ssa_detect_rate": float(det_res["carla_transformer_ssa"]["mean_detect_rate"][i]),
            "tf_ssa_mean_score": float(det_res["carla_transformer_ssa"]["mean_score"][i]),
            "lw_detected": int(det_res["mahalanobis_lw"]["preds"][i]),
            "ssa_res_uniform_detected": int(det_res["ssa_residual_uniform"]["preds"][i]),
            "ssa_res_hrms_detected": int(det_res["ssa_residual_healthy_rms"]["preds"][i]),
            "pca_var99_detected": int(det_res["pca_var99"]["preds"][i]),
        }
        pair_records.append(rec)

    _write_csv(out_dir / "paired_ratio_audit.csv", pair_records)

    # Anchor false-alarm check (15 healthy anchors across 2, 4, 8 ohm)
    anc_indices = [i for i, r in enumerate(rows) if r["role"] == "anchor"]
    anchor_fp = {
        "n_anchors": len(anc_indices),
        "tf_ssa_mean_fp_rate": float(
            np.mean(det_res["carla_transformer_ssa"]["mean_detect_rate"][anc_indices])
        ),
        "lw_fp": int(np.sum(det_res["mahalanobis_lw"]["preds"][anc_indices])),
        "ssa_res_uniform_fp": int(np.sum(det_res["ssa_residual_uniform"]["preds"][anc_indices])),
    }

    # Exact PSIM check on Adrián's nominal Cout=0.70 point at 2, 4, 8 ohm
    cout070_nominal = [
        {
            "load_ohm": r["load_ohm"],
            "nom_ratio_rel_fault_l2": r["nom_ratio_rel_fault_l2"],
            "nom_ratio_rel_delta_l2": r["nom_ratio_rel_delta_l2"],
            "nom_ratio_delta_cosine": r["nom_ratio_delta_cosine"],
            "known_load_rel_fault_l2": r["known_load_rel_fault_l2"],
            "tf_ssa_detect_rate": r["tf_ssa_detect_rate"],
        }
        for r in pair_records
        if r["severity_tier"] == "boundary_0p70"
    ]
    print("  Nominal Cout=0.70 PSIM check:")
    for item in cout070_nominal:
        print(
            f"    R={item['load_ohm']:.0f} ohm | e/||H_f||={item['nom_ratio_rel_fault_l2']*100:.2f}% "
            f"| e/||dH||={item['nom_ratio_rel_delta_l2']*100:.2f}% "
            f"| known-R e/||H_f||={item['known_load_rel_fault_l2']*100:.3f}% "
            f"| cos={item['nom_ratio_delta_cosine']:.3f} | TF_det={item['tf_ssa_detect_rate']*100:.0f}%"
        )

    # Aggregate by (fault_component, load_ohm) on main 3-tier pairs (exclude duplicate boundary_0p70)
    main_pairs = [r for r in pair_records if r["severity_tier"] != "boundary_0p70"]
    by_mode_load: Dict[str, Any] = {}
    for comp in ACTIVE_FAULT_FIVE:
        by_mode_load[comp] = {}
        for load_ohm in (2.0, 4.0, 8.0):
            sub = [
                r for r in main_pairs if r["fault_component"] == comp and abs(r["load_ohm"] - load_ohm) < 1e-6
            ]
            sub_nom = [r for r in sub if r["is_nominal_unit"] == 1]
            sub_inband = [r for r in sub if r["severity_tier"] in ("moderate", "severe")]
            by_mode_load[comp][f"{load_ohm:.0f}ohm"] = {
                "n_pairs": len(sub),
                "median_nom_rel_fault_l2": float(np.median([r["nom_ratio_rel_fault_l2"] for r in sub])),
                "median_nom_rel_delta_l2": float(np.median([r["nom_ratio_rel_delta_l2"] for r in sub])),
                "median_nom_unit_only_rel_fault_l2": float(
                    np.median([r["nom_ratio_rel_fault_l2"] for r in sub_nom])
                ),
                "median_anchor_rel_nom_load_fault_l2": float(
                    np.median([r["anchor_rel_nom_load_rel_fault_l2"] for r in sub])
                ),
                "median_known_load_rel_fault_l2": float(
                    np.median([r["known_load_rel_fault_l2"] for r in sub])
                ),
                "median_delta_cosine": float(np.median([r["nom_ratio_delta_cosine"] for r in sub])),
                "median_resonance_nom_rel_fault_l2": float(
                    np.median([r["band_resonance_nom_rel_fault_l2"] for r in sub])
                ),
                "median_dc_nom_rel_fault_l2": float(
                    np.median([r["band_dc_low_nom_rel_fault_l2"] for r in sub])
                ),
                "median_hf_nom_rel_fault_l2": float(
                    np.median([r["band_hf_esr_nom_rel_fault_l2"] for r in sub])
                ),
                "tf_ssa_detect_all_tiers": float(np.mean([r["tf_ssa_detect_rate"] for r in sub])),
                "tf_ssa_detect_inband": float(np.mean([r["tf_ssa_detect_rate"] for r in sub_inband])),
                "lw_detect_all_tiers": float(np.mean([r["lw_detected"] for r in sub])),
                "ssa_res_uniform_detect_all_tiers": float(
                    np.mean([r["ssa_res_uniform_detected"] for r in sub])
                ),
            }

    # Global correlation between ratio error / delta cosine and detection rate
    err_arr = np.array([r["nom_ratio_rel_fault_l2"] for r in main_pairs])
    derr_arr = np.array([r["nom_ratio_rel_delta_l2"] for r in main_pairs])
    cos_arr = np.array([r["nom_ratio_delta_cosine"] for r in main_pairs])
    det_arr = np.array([r["tf_ssa_detect_rate"] for r in main_pairs])
    rho_err, p_err = spearmanr(err_arr, det_arr)
    rho_derr, p_derr = spearmanr(derr_arr, det_arr)
    rho_cos, p_cos = spearmanr(cos_arr, det_arr)

    summary = {
        "n_total_pairs": len(pair_records),
        "n_main_3tier_pairs": len(main_pairs),
        "anchor_fp": anchor_fp,
        "cout070_nominal_psim": cout070_nominal,
        "by_mode_and_load": by_mode_load,
        "correlations_with_tf_detection": {
            "spearman_nom_rel_fault_l2_vs_detect": {"rho": float(rho_err), "p": float(p_err)},
            "spearman_nom_rel_delta_l2_vs_detect": {"rho": float(rho_derr), "p": float(p_derr)},
            "spearman_delta_cosine_vs_detect": {"rho": float(rho_cos), "p": float(p_cos)},
        },
    }
    (out_dir / "paired_ratio_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(
        f"  Saved paired ratio audit ({len(pair_records)} pairs); "
        f"Spearman(e/||H_f||, TF_det)={rho_err:.3f}, Spearman(cos, TF_det)={rho_cos:.3f}"
    )
    return summary


# =============================================================================
# 2. Frozen Independent Cohort & Intermediate Severities (`dataset_03_independent`)
# =============================================================================
def _summarize_independent_slice(
    name: str,
    healthy_scores: np.ndarray,
    fault_scores: np.ndarray,
    frozen_th: float,
    fault_components: List[str],
) -> Dict[str, Any]:
    fp = int(np.sum(healthy_scores > frozen_th))
    n_h = len(healthy_scores)
    fpr = fp / float(n_h)
    fpr_lo, fpr_hi = wilson_confidence_interval(fp, n_h)

    tp = int(np.sum(fault_scores > frozen_th))
    n_f = len(fault_scores)
    rec = tp / float(n_f)
    rec_lo, rec_hi = wilson_confidence_interval(tp, n_f)
    prec = tp / float(max(tp + fp, 1))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    y = np.concatenate([np.zeros(n_h, dtype=int), np.ones(n_f, dtype=int)])
    s = np.concatenate([healthy_scores, fault_scores])
    from sklearn.metrics import roc_auc_score

    auc_roc = float(roc_auc_score(y, s))
    ap05 = compute_prevalence_adjusted_prauc(y, s, 0.05)

    mfpr025 = compute_matched_fpr_recall(healthy_scores, fault_scores, target_fpr=0.025)
    mfpr05 = compute_matched_fpr_recall(healthy_scores, fault_scores, target_fpr=0.05)

    per_mode: Dict[str, Any] = {}
    for comp in ACTIVE_FAULT_FIVE:
        mask = np.array([c == comp for c in fault_components], dtype=bool)
        if not np.any(mask):
            continue
        sub_s = fault_scores[mask]
        k_c = int(np.sum(sub_s > frozen_th))
        n_c = int(mask.sum())
        c_lo, c_hi = wilson_confidence_interval(k_c, n_c)
        c_mfpr025 = compute_matched_fpr_recall(healthy_scores, sub_s, target_fpr=0.025)
        c_mfpr05 = compute_matched_fpr_recall(healthy_scores, sub_s, target_fpr=0.05)
        per_mode[comp] = {
            "n": n_c,
            "tp_frozen": k_c,
            "recall_frozen": k_c / float(n_c),
            "ci_low": c_lo,
            "ci_high": c_hi,
            "recall_matched_fpr025": float(c_mfpr025["recall"]),
            "recall_matched_fpr05": float(c_mfpr05["recall"]),
        }

    return {
        "slice": name,
        "n_healthy": n_h,
        "n_fault": n_f,
        "fp_frozen": fp,
        "fpr_frozen": fpr,
        "fpr_ci_low": fpr_lo,
        "fpr_ci_high": fpr_hi,
        "precision_frozen": prec,
        "recall_frozen": rec,
        "recall_ci_low": rec_lo,
        "recall_ci_high": rec_hi,
        "f1_frozen": f1,
        "auc_roc": auc_roc,
        "auc_pr_pi05": ap05,
        "matched_fpr025_recall": float(mfpr025["recall"]),
        "matched_fpr05_recall": float(mfpr05["recall"]),
        "per_mode": per_mode,
    }


def run_independent_cohort_evaluation(
    cohort_dir: Path,
    dataset02: Any,
    frozen_classical: Dict[str, Tuple[Any, float, np.ndarray]],
    ssa_models: List[ContrastiveAutoencoder],
    tf_frozen_scorers: List[Tuple[EmbeddingAnomalyScorer, float, np.ndarray]],
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n=== [5B] Independent Cohort & Intermediate Severities (Frozen Detector) ===")
    rows, raw_polar = _load_cohort_with_metadata(cohort_dir)
    X_clean = dataset02.preprocessor.transform(raw_polar)
    X_noisy015 = dataset02.preprocessor.transform(
        inject_fra_measurement_noise(raw_polar, 0.15, 0.75, seed=903)
    )

    # Prepare dataset_02 noisy healthy calibration references for the recalibrated 0.15 dB check
    splits = dataset02._splits
    fv_norm_mask = np.asarray(dataset02.fit_val_labels, dtype=int) == 0
    tr_n015 = dataset02.preprocessor.transform(
        inject_fra_measurement_noise(dataset02._raw_data[splits["train_idx"]], 0.15, 0.75, seed=901)
    )
    fvn_n015 = dataset02.preprocessor.transform(
        inject_fra_measurement_noise(
            dataset02._raw_data[splits["fit_val_idx"]][fv_norm_mask], 0.15, 0.75, seed=902
        )
    )

    strata = np.array([r["stratum"] for r in rows])
    fcomps = [r["fault_component"] for r in rows]

    idx_h = np.where(strata == "healthy_inrange")[0]
    idx_inter = np.where(strata == "intermediate_single")[0]
    idx_inband = np.where(strata == "inband_single")[0]
    idx_eh = np.where(strata == "extrap_healthy")[0]
    idx_ef = np.where(strata == "extrap_single")[0]

    slice_defs = [
        ("inband_inrange", idx_h, idx_inband),
        ("intermediate_guardband", idx_h, idx_inter),
        ("extrap_8_10ohm", idx_eh, idx_ef),
    ]

    summary: Dict[str, Any] = {
        "cohort": "dataset_03_independent",
        "counts": {
            "healthy_inrange": int(len(idx_h)),
            "intermediate_single": int(len(idx_inter)),
            "inband_single": int(len(idx_inband)),
            "extrap_healthy": int(len(idx_eh)),
            "extrap_single": int(len(idx_ef)),
        },
        "clean_frozen": {},
        "noisy015_frozen": {},
        "noisy015_recalibrated": {},
    }

    # --- Evaluate classical & SSA physical residual detectors ---
    for dkey, (det, th_clean, _) in frozen_classical.items():
        s_clean = det.score(X_clean)
        s_noisy = det.score(X_noisy015)
        th_recal = float(np.percentile(det.score(fvn_n015), 97.5))

        for reg_name, scores_arr, th_use in (
            ("clean_frozen", s_clean, th_clean),
            ("noisy015_frozen", s_noisy, th_clean),
            ("noisy015_recalibrated", s_noisy, th_recal),
        ):
            summary[reg_name][dkey] = {}
            for sname, ih, iflt in slice_defs:
                summary[reg_name][dkey][sname] = _summarize_independent_slice(
                    sname,
                    scores_arr[ih],
                    scores_arr[iflt],
                    th_use,
                    [fcomps[k] for k in iflt],
                )

    # --- Evaluate 10-seed CARLA-Transformer (SSA) ---
    tf_per_sample_clean_detect = np.zeros(len(rows), dtype=np.float64)
    tf_per_sample_clean_score = np.zeros(len(rows), dtype=np.float64)

    for reg_name in ("clean_frozen", "noisy015_frozen", "noisy015_recalibrated"):
        summary[reg_name]["carla_transformer_ssa"] = {}

    per_reg_slice_seeds: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        reg: {sname: [] for sname, _, _ in slice_defs}
        for reg in ("clean_frozen", "noisy015_frozen", "noisy015_recalibrated")
    }

    for seed, mdl, (sc_clean, th_clean, _) in zip(SEEDS_10, ssa_models, tf_frozen_scorers):
        e_clean = _get_embeddings_batched(mdl, X_clean, key="projection")
        s_clean = sc_clean.score(e_clean)
        tf_per_sample_clean_detect += (s_clean > th_clean).astype(np.float64) / len(SEEDS_10)
        tf_per_sample_clean_score += s_clean / len(SEEDS_10)

        e_noisy = _get_embeddings_batched(mdl, X_noisy015, key="projection")
        s_noisy_frozen = sc_clean.score(e_noisy)

        # Recalibrated on dataset_02 noisy healthy only (zero dataset_03 leakage!)
        tr_n_e = _get_embeddings_batched(mdl, tr_n015, key="projection")
        fvn_n_e = _get_embeddings_batched(mdl, fvn_n015, key="projection")
        sc_recal = EmbeddingAnomalyScorer(tr_n_e, method="knn", k=5, normalize=True)
        th_recal = float(np.percentile(sc_recal.score(fvn_n_e), 97.5))
        s_noisy_recal = sc_recal.score(e_noisy)

        for reg_name, s_arr, th_use in (
            ("clean_frozen", s_clean, th_clean),
            ("noisy015_frozen", s_noisy_frozen, th_clean),
            ("noisy015_recalibrated", s_noisy_recal, th_recal),
        ):
            for sname, ih, iflt in slice_defs:
                per_reg_slice_seeds[reg_name][sname].append(
                    _summarize_independent_slice(
                        sname,
                        s_arr[ih],
                        s_arr[iflt],
                        th_use,
                        [fcomps[k] for k in iflt],
                    )
                )

    scalar_keys = (
        "fp_frozen",
        "fpr_frozen",
        "precision_frozen",
        "recall_frozen",
        "f1_frozen",
        "auc_roc",
        "auc_pr_pi05",
        "matched_fpr025_recall",
        "matched_fpr05_recall",
    )
    for reg_name in ("clean_frozen", "noisy015_frozen", "noisy015_recalibrated"):
        for sname, _, _ in slice_defs:
            seed_dicts = per_reg_slice_seeds[reg_name][sname]
            agg_block: Dict[str, Any] = {
                "n_healthy": seed_dicts[0]["n_healthy"],
                "n_fault": seed_dicts[0]["n_fault"],
                **{k: _agg([float(d[k]) for d in seed_dicts]) for k in scalar_keys},
                "per_mode": {},
            }
            for comp in ACTIVE_FAULT_FIVE:
                if comp in seed_dicts[0]["per_mode"]:
                    agg_block["per_mode"][comp] = {
                        "n": seed_dicts[0]["per_mode"][comp]["n"],
                        "recall_frozen": _agg(
                            [float(d["per_mode"][comp]["recall_frozen"]) for d in seed_dicts]
                        ),
                        "recall_matched_fpr025": _agg(
                            [float(d["per_mode"][comp]["recall_matched_fpr025"]) for d in seed_dicts]
                        ),
                        "recall_matched_fpr05": _agg(
                            [float(d["per_mode"][comp]["recall_matched_fpr05"]) for d in seed_dicts]
                        ),
                    }
            summary[reg_name]["carla_transformer_ssa"][sname] = agg_block

    # Persist per-sample CSV for severity-load-detectability plotting (Figure 3!)
    lw_s = frozen_classical["mahalanobis_lw"][0].score(X_clean)
    lw_th = frozen_classical["mahalanobis_lw"][1]
    ssa_u_s = frozen_classical["ssa_residual_uniform"][0].score(X_clean)
    ssa_u_th = frozen_classical["ssa_residual_uniform"][1]
    pca4_s = frozen_classical["pca_var99"][0].score(X_clean)
    pca4_th = frozen_classical["pca_var99"][1]

    sample_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        sample_rows.append(
            {
                "filename": r["filename"],
                "stratum": r["stratum"],
                "label": r["label"],
                "fault_component": r["fault_component"],
                "load_ohm": float(r["load_ohm"]),
                **{c: float(r[c]) for c in COMPONENTS_SIX},
                "tf_ssa_detect_rate": float(tf_per_sample_clean_detect[i]),
                "tf_ssa_mean_score": float(tf_per_sample_clean_score[i]),
                "lw_detected": int(lw_s[i] > lw_th),
                "lw_score": float(lw_s[i]),
                "ssa_res_uniform_detected": int(ssa_u_s[i] > ssa_u_th),
                "ssa_res_uniform_score": float(ssa_u_s[i]),
                "pca_var99_detected": int(pca4_s[i] > pca4_th),
            }
        )
    _write_csv(out_dir / "independent_cohort_samples.csv", sample_rows)
    (out_dir / "independent_cohort_eval.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    # Concise console summary
    for reg_name in ("clean_frozen", "noisy015_frozen", "noisy015_recalibrated"):
        print(f"  [{reg_name}]")
        for sname in ("inband_inrange", "intermediate_guardband", "extrap_8_10ohm"):
            tf_b = summary[reg_name]["carla_transformer_ssa"][sname]
            lw_b = summary[reg_name]["mahalanobis_lw"][sname]
            ss_b = summary[reg_name]["ssa_residual_uniform"][sname]
            print(
                f"    {sname:22s} | TF F1={tf_b['f1_frozen']['mean']:.4f} "
                f"(FPR={tf_b['fpr_frozen']['mean']*100:4.1f}%, Rec={tf_b['recall_frozen']['mean']*100:4.1f}%, AP05={tf_b['auc_pr_pi05']['mean']:.4f}) | "
                f"LW F1={lw_b['f1_frozen']:.4f} (FPR={lw_b['fpr_frozen']*100:4.1f}%) | "
                f"SSA-Res F1={ss_b['f1_frozen']:.4f} (FPR={ss_b['fpr_frozen']*100:4.1f}%)"
            )
    return summary


# =============================================================================
# 3. Strict Unseen-Load Holdout Retraining (`load_holdout_study`)
# =============================================================================
def run_unseen_load_holdout_study(
    dataset02: Any,
    ind_cohort_dir: Path,
    arch_cfg: Dict[str, Any],
    study_exp: Path,
    ssa_spec: BuckConverter,
    out_dir: Path,
) -> Dict[str, Any]:
    print("\n=== [5C] Strict Unseen-Load Holdout Retraining (5 paired seeds) ===")
    freqs = np.asarray(dataset02.frequencies, dtype=np.float64)
    ind_rows, ind_polar = _load_cohort_with_metadata(ind_cohort_dir)

    # Collect dataset_02 raw sweeps + metadata
    ds2_polar = np.asarray(dataset02._raw_data, dtype=np.float64)
    ds2_labels = np.asarray(
        [0 if dataset02._metadata[i].label == "normal" else 1 for i in range(len(dataset02._metadata))],
        dtype=int,
    )
    ds2_vars = [dataset02._metadata[i].variations for i in range(len(dataset02._metadata))]
    ds2_loads = np.array([4.0 * (1.0 + float(v.get("Rout", 0.0)) / 100.0) for v in ds2_vars])

    # Collect independent cohort slices (only inband_single & healthy_inrange & extrap for fair benchmark)
    ind_strata = np.array([r["stratum"] for r in ind_rows])
    ind_loads = np.array([float(r["load_ohm"]) for r in ind_rows])
    ind_labels = np.array([0 if r["label"] == "normal" else 1 for r in ind_rows], dtype=int)
    ind_vars = [_row_to_variations(r) for r in ind_rows]

    scenarios = [
        {
            "name": "extrapolation_2p5_6p5",
            "description": "Train/scale/calibrate strictly on R_out in [2.5, 6.5] ohm; test on unseen [2.0, 2.5) U (6.5, 8.0] ohm",
            "train_load_fn": lambda r: (r >= 2.5) & (r <= 6.5),
            "unseen_load_fn": lambda r: ((r >= 2.0) & (r < 2.5)) | ((r > 6.5) & (r <= 8.0)),
            "train_load_mult_bounds": (2.5 / 4.0, 6.5 / 4.0),
        },
        {
            "name": "interpolation_excl_3p5_5p5",
            "description": "Train/scale/calibrate strictly on R_out in [2.0, 3.5) U (5.5, 8.0] ohm; test on unseen central [3.5, 5.5] ohm",
            "train_load_fn": lambda r: ((r >= 2.0) & (r < 3.5)) | ((r > 5.5) & (r <= 8.0)),
            "unseen_load_fn": lambda r: (r >= 3.5) & (r <= 5.5),
            "train_load_mult_bounds": (0.50, 2.00),
        },
    ]

    holdout_summary: Dict[str, Any] = {"seeds": SEEDS_5, "scenarios": {}}
    holdout_rows: List[Dict[str, Any]] = []

    for sc in scenarios:
        sc_name = sc["name"]
        print(f"\n--- Load Holdout Scenario: {sc_name} ---")

        # Healthy pool from dataset_02 strictly inside train_load_fn (75% train, 25% val)
        ds2_h_in = np.where((ds2_labels == 0) & sc["train_load_fn"](ds2_loads))[0]
        rng = np.random.default_rng(701)
        perm = rng.permutation(ds2_h_in)
        n_tr = int(round(0.75 * len(perm)))
        tr_idx = perm[:n_tr]
        val_idx = perm[n_tr:]

        raw_tr = ds2_polar[tr_idx]
        raw_val = ds2_polar[val_idx]

        # Fit brand-new leak-free DataPreprocessor strictly on restricted-load healthy training sweeps!
        pre = DataPreprocessor(normalization_method="standard", use_real_imag=True)
        X_tr = pre.fit_transform(raw_tr)
        X_val = pre.transform(raw_val)

        # Build held-out test sets:
        # (a) Unseen load band: combine ds2 (all faults + healthy outside train_load_fn) + ind (healthy_inrange + inband_single)
        ds2_unseen_mask = sc["unseen_load_fn"](ds2_loads)
        ind_inrange_mask = np.isin(ind_strata, ["healthy_inrange", "inband_single"])
        ind_unseen_mask = ind_inrange_mask & sc["unseen_load_fn"](ind_loads)

        raw_te_unseen = np.concatenate([ds2_polar[ds2_unseen_mask], ind_polar[ind_unseen_mask]], axis=0)
        y_te_unseen = np.concatenate([ds2_labels[ds2_unseen_mask], ind_labels[ind_unseen_mask]], axis=0)
        v_te_unseen = [ds2_vars[i] for i in np.where(ds2_unseen_mask)[0]] + [
            ind_vars[i] for i in np.where(ind_unseen_mask)[0]
        ]

        # (b) Seen load band (strictly independent sweeps from dataset_03_independent inside train_load_fn!)
        ind_seen_mask = ind_inrange_mask & sc["train_load_fn"](ind_loads)
        raw_te_seen = ind_polar[ind_seen_mask]
        y_te_seen = ind_labels[ind_seen_mask]
        v_te_seen = [ind_vars[i] for i in np.where(ind_seen_mask)[0]]

        X_te_unseen = pre.transform(raw_te_unseen)
        X_te_seen = pre.transform(raw_te_seen)

        # Noisy (0.15 dB / 0.75 deg) test & healthy calibration views
        X_tr_n = pre.transform(inject_fra_measurement_noise(raw_tr, 0.15, 0.75, seed=801))
        X_val_n = pre.transform(inject_fra_measurement_noise(raw_val, 0.15, 0.75, seed=802))
        X_te_unseen_n = pre.transform(inject_fra_measurement_noise(raw_te_unseen, 0.15, 0.75, seed=803))

        pca_rank = select_pca_rank_unsupervised(X_tr, variance_threshold=0.99)
        print(
            f"  n_train={len(X_tr)}, n_val={len(X_val)}, "
            f"unseen_test={len(X_te_unseen)} (H={int(np.sum(y_te_unseen==0))}, F={int(np.sum(y_te_unseen==1))}), "
            f"seen_ind_test={len(X_te_seen)}, pca_rank_99={pca_rank}"
        )

        # Fit classical & physical residual comparators strictly on X_tr
        bounds_restricted = dict(DEFAULT_HEALTHY_BOUNDS)
        bounds_restricted["Rout"] = sc["train_load_mult_bounds"]
        bounds_wide = dict(DEFAULT_HEALTHY_BOUNDS)
        bounds_wide["Rout"] = (0.50, 2.50)  # [2, 10] ohm

        det_map: Dict[str, Any] = {
            "mahalanobis_lw": MahalanobisDetector(ridge=None).fit(X_tr),
            "pca_var99": PCAReconstructionDetector(n_components=pca_rank, seed=42).fit(X_tr),
            "ssa_residual_restricted_R": SSAManifoldResidualDetector(
                frequencies=freqs,
                converter=ssa_spec,
                healthy_bounds=bounds_restricted,
                preprocessor=pre,
                weighting="uniform",
            ).fit(X_tr),
            "ssa_residual_wide_R": SSAManifoldResidualDetector(
                frequencies=freqs,
                converter=ssa_spec,
                healthy_bounds=bounds_wide,
                preprocessor=pre,
                weighting="uniform",
            ).fit(X_tr),
        }

        sc_block: Dict[str, Any] = {
            "description": sc["description"],
            "n_train": int(len(X_tr)),
            "n_val": int(len(X_val)),
            "n_unseen_healthy": int(np.sum(y_te_unseen == 0)),
            "n_unseen_fault": int(np.sum(y_te_unseen == 1)),
            "n_seen_healthy": int(np.sum(y_te_seen == 0)),
            "n_seen_fault": int(np.sum(y_te_seen == 1)),
            "pca_rank_99": int(pca_rank),
            "detectors": {},
        }

        for dkey, det in det_map.items():
            s_val_c = det.score(X_val)
            s_val_n = det.score(X_val_n)
            ev_unseen_c = evaluate_detector_scores(s_val_c, det.score(X_te_unseen), y_te_unseen, v_te_unseen)
            ev_seen_c = evaluate_detector_scores(s_val_c, det.score(X_te_seen), y_te_seen, v_te_seen)
            s_unseen_n = det.score(X_te_unseen_n)
            ev_unseen_nf = evaluate_detector_scores(s_val_c, s_unseen_n, y_te_unseen, v_te_unseen)
            ev_unseen_nr = evaluate_detector_scores(s_val_n, s_unseen_n, y_te_unseen, v_te_unseen)

            sc_block["detectors"][dkey] = {
                "unseen_clean": ev_unseen_c,
                "seen_clean": ev_seen_c,
                "unseen_noisy015_frozen": ev_unseen_nf,
                "unseen_noisy015_recalibrated": ev_unseen_nr,
            }
            for tag, ev in (
                ("unseen_clean", ev_unseen_c),
                ("seen_clean", ev_seen_c),
                ("unseen_noisy015_frozen", ev_unseen_nf),
                ("unseen_noisy015_recalibrated", ev_unseen_nr),
            ):
                holdout_rows.append(
                    {"scenario": sc_name, "detector": dkey, "seed": 0, "eval_split": tag, **ev}
                )
            print(
                f"  {dkey:26s} | Unseen F1={ev_unseen_c['zero_p975_f1']:.4f} (FPR={ev_unseen_c['fpr_p975']*100:4.1f}%, AP05={ev_unseen_c['auc_pr_pi05']:.4f}) | "
                f"Seen F1={ev_seen_c['zero_p975_f1']:.4f} | Noisy015 Frozen={ev_unseen_nf['zero_p975_f1']:.4f} Recal={ev_unseen_nr['zero_p975_f1']:.4f}"
            )

        # Retrain 5 seeds of CARLA-Transformer (SSA) and (Heuristic) strictly on restricted-load X_tr
        for use_phys, dkey in ((True, "carla_transformer_ssa"), (False, "carla_transformer_heuristic")):
            seed_results: Dict[str, List[Dict[str, Any]]] = {
                "unseen_clean": [],
                "seen_clean": [],
                "unseen_noisy015_frozen": [],
                "unseen_noisy015_recalibrated": [],
            }
            for seed in SEEDS_5:
                rdir = study_exp / "load_holdout" / sc_name / dkey / f"seed_{seed}"
                mdl = _train_or_load_holdout_transformer(
                    arch_cfg=arch_cfg,
                    seed=seed,
                    run_dir=rdir,
                    train_x=X_tr,
                    val_x=X_val,
                    frequencies=freqs,
                    preprocessor=pre,
                    use_physics=use_phys,
                    converter_spec=ssa_spec,
                )
                tr_e = _get_embeddings_batched(mdl, X_tr, key="projection")
                val_e = _get_embeddings_batched(mdl, X_val, key="projection")
                te_u_e = _get_embeddings_batched(mdl, X_te_unseen, key="projection")
                te_s_e = _get_embeddings_batched(mdl, X_te_seen, key="projection")
                te_un_e = _get_embeddings_batched(mdl, X_te_unseen_n, key="projection")

                sc_c = EmbeddingAnomalyScorer(tr_e, method="knn", k=5, normalize=True)
                s_val_c = sc_c.score(val_e)

                ev_uc = evaluate_detector_scores(s_val_c, sc_c.score(te_u_e), y_te_unseen, v_te_unseen)
                ev_sc = evaluate_detector_scores(s_val_c, sc_c.score(te_s_e), y_te_seen, v_te_seen)
                ev_unf = evaluate_detector_scores(s_val_c, sc_c.score(te_un_e), y_te_unseen, v_te_unseen)

                tr_ne = _get_embeddings_batched(mdl, X_tr_n, key="projection")
                val_ne = _get_embeddings_batched(mdl, X_val_n, key="projection")
                sc_n = EmbeddingAnomalyScorer(tr_ne, method="knn", k=5, normalize=True)
                ev_unr = evaluate_detector_scores(
                    sc_n.score(val_ne), sc_n.score(te_un_e), y_te_unseen, v_te_unseen
                )

                for tag, ev in (
                    ("unseen_clean", ev_uc),
                    ("seen_clean", ev_sc),
                    ("unseen_noisy015_frozen", ev_unf),
                    ("unseen_noisy015_recalibrated", ev_unr),
                ):
                    seed_results[tag].append(ev)
                    holdout_rows.append(
                        {"scenario": sc_name, "detector": dkey, "seed": seed, "eval_split": tag, **ev}
                    )
                keras.backend.clear_session()

            agg_metrics = (
                "zero_p975_f1",
                "zero_p975_precision",
                "zero_p975_recall",
                "fp_p975",
                "fpr_p975",
                "auc_roc",
                "auc_pr_pi05",
                "matched_fpr05_recall",
                "recall_cout_single",
                "recall_esrc_single",
                "recall_lout_single",
                "recall_esrl_single",
                "recall_rds1_single",
                "recall_multi_fault",
            )
            sc_block["detectors"][dkey] = {
                tag: {m: _agg([float(e[m]) for e in evs]) for m in agg_metrics}
                for tag, evs in seed_results.items()
            }
            uc_m = sc_block["detectors"][dkey]["unseen_clean"]
            sc_m = sc_block["detectors"][dkey]["seen_clean"]
            unf_m = sc_block["detectors"][dkey]["unseen_noisy015_frozen"]
            unr_m = sc_block["detectors"][dkey]["unseen_noisy015_recalibrated"]
            print(
                f"  {dkey:26s} | Unseen F1={uc_m['zero_p975_f1']['mean']:.4f} "
                f"(FPR={uc_m['fpr_p975']['mean']*100:4.1f}%, AP05={uc_m['auc_pr_pi05']['mean']:.4f}) | "
                f"Seen F1={sc_m['zero_p975_f1']['mean']:.4f} | "
                f"Noisy015 Frozen={unf_m['zero_p975_f1']['mean']:.4f} Recal={unr_m['zero_p975_f1']['mean']:.4f}"
            )

        holdout_summary["scenarios"][sc_name] = sc_block

    _write_csv(out_dir / "unseen_load_holdout.csv", holdout_rows)
    (out_dir / "unseen_load_holdout.json").write_text(
        json.dumps(holdout_summary, indent=2) + "\n"
    )
    print(f"\nSaved unseen-load holdout results to {out_dir}")
    return holdout_summary


def main() -> None:
    import argparse
    import tensorflow as tf

    parser = argparse.ArgumentParser()
    parser.add_argument("--only-holdout", action="store_true")
    args = parser.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    data_root = ROOT / "data" / "buck" / "buck_data_v2"
    frozen_exp = ROOT / "experiments" / "dataset_01_run_06_corrected"
    study_exp = ROOT / "experiments" / "dataset_02_mlwa_study"
    cache_dir = ROOT / "cache"
    out_dir = ROOT / "papers" / "results" / "mlwa_study_dataset02"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset02 = prepare_or_load_stratified_dataset02(
        data_root / "dataset_02", study_exp, cache_dir
    )
    freqs = np.asarray(dataset02.frequencies, dtype=np.float64)
    ssa_spec = BuckConverter(include_parasitic_drop=True, rds_low=0.0)
    tf_cfg = json.loads((frozen_exp / "carla_transformer" / "model_config.json").read_text())

    if not args.only_holdout:
        fv_norm_mask = np.asarray(dataset02.fit_val_labels, dtype=int) == 0
        fv_norm_clean = dataset02.fit_val_data[fv_norm_mask]
        pca_rank_99 = select_pca_rank_unsupervised(dataset02.train_data, variance_threshold=0.99)

        frozen_classical: Dict[str, Tuple[Any, float, np.ndarray]] = {}
        for key, det in [
            ("mahalanobis_lw", MahalanobisDetector(ridge=None).fit(dataset02.train_data)),
            ("pca_var99", PCAReconstructionDetector(n_components=pca_rank_99, seed=42).fit(dataset02.train_data)),
            ("pca_d8_retro", PCAReconstructionDetector(n_components=8, seed=42).fit(dataset02.train_data)),
            (
                "ssa_residual_uniform",
                SSAManifoldResidualDetector(
                    frequencies=freqs,
                    converter=ssa_spec,
                    preprocessor=dataset02.preprocessor,
                    weighting="uniform",
                ).fit(dataset02.train_data),
            ),
            (
                "ssa_residual_healthy_rms",
                SSAManifoldResidualDetector(
                    frequencies=freqs,
                    converter=ssa_spec,
                    preprocessor=dataset02.preprocessor,
                    weighting="healthy_rms",
                ).fit(dataset02.train_data),
            ),
        ]:
            s_val = det.score(fv_norm_clean)
            th975 = float(np.percentile(s_val, 97.5))
            frozen_classical[key] = (det, th975, s_val)

        ssa_models = _load_frozen_ssa_transformers(study_exp, tf_cfg, SEEDS_10)
        tf_frozen_scorers: List[Tuple[EmbeddingAnomalyScorer, float, np.ndarray]] = []
        for mdl in ssa_models:
            tr_e = _get_embeddings_batched(mdl, dataset02.train_data, key="projection")
            fvn_e = _get_embeddings_batched(mdl, fv_norm_clean, key="projection")
            scorer = EmbeddingAnomalyScorer(tr_e, method="knn", k=5, normalize=True)
            s_val = scorer.score(fvn_e)
            th975 = float(np.percentile(s_val, 97.5))
            tf_frozen_scorers.append((scorer, th975, s_val))

        run_paired_ratio_audit(
            cohort_dir=data_root / "dataset_03_paired_ratio_audit",
            frequencies=freqs,
            preprocessor=dataset02.preprocessor,
            ssa_spec=ssa_spec,
            frozen_classical=frozen_classical,
            ssa_models=ssa_models,
            tf_frozen_scorers=tf_frozen_scorers,
            out_dir=out_dir,
        )

        run_independent_cohort_evaluation(
            cohort_dir=data_root / "dataset_03_independent",
            dataset02=dataset02,
            frozen_classical=frozen_classical,
            ssa_models=ssa_models,
            tf_frozen_scorers=tf_frozen_scorers,
            out_dir=out_dir,
        )

        del ssa_models, tf_frozen_scorers
        keras.backend.clear_session()

    run_unseen_load_holdout_study(
        dataset02=dataset02,
        ind_cohort_dir=data_root / "dataset_03_independent",
        arch_cfg=tf_cfg,
        study_exp=study_exp,
        ssa_spec=ssa_spec,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
