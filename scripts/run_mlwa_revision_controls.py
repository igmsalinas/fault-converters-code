#!/usr/bin/env python3
"""MLWA Revision Controls on Variable-Load `dataset_02`.

Executes and persists all Python-side experiments requested during editorial review:
1. Full clean benchmark on `dataset_02` adding the bounded SSA physical-manifold
   residual comparator (`SSAManifoldResidualDetector`, both `uniform` complex L2
   and `healthy_rms` Gauss-Markov weightings), zero-label PCA rank selection
   (`99%` explained variance), exact per-mode group sizes (`n`), observed false
   positives (`FP/100`) with Wilson CIs, matched-FPR recalls (2.5% and 5%), and
   per-sweep inference runtime comparisons.
2. Seven-level FRA polar measurement-noise sweep (`0.00..0.60 dB`, `0.00..3.00 deg`)
   strictly separating:
   - `frozen`: clean model, clean reference bank, and clean `p97.5` threshold
     applied unchanged to noisy test sweeps (uncalibrated noise shift).
   - `recalibrated`: matched calibration of reference bank / `p97.5` threshold
     using noisy healthy sweeps at the operating jitter level.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import keras
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_dataset02_extended_study import _agg
from scripts.run_dataset02_mlwa_benchmark import (
    _get_embeddings_batched,
    _write_csv,
    prepare_or_load_stratified_dataset02,
)
from src.data.physics_anomaly import BuckConverter
from src.evaluation.baselines import (
    IsolationForestDetector,
    MahalanobisDetector,
    OneClassSVMDetector,
    PCAReconstructionDetector,
    RawKNNDetector,
    SupervisedOracleDetector,
)
from src.evaluation.fault_analysis import (
    compute_prevalence_adjusted_prauc,
    inject_fra_measurement_noise,
    paired_sign_flip_test,
)
from src.evaluation.physical_residual import (
    SSAManifoldResidualDetector,
    compute_matched_fpr_recall,
    wilson_confidence_interval,
)
from src.evaluation.protocols import (
    evaluate_detector_scores,
    evaluate_embedding_model_noise_pair,
    evaluate_feature_detector_noise_pair,
    select_pca_rank_unsupervised,
)
from src.inference.scoring import EmbeddingAnomalyScorer
from src.models.contrastive_ae import ContrastiveAutoencoder

SEEDS_10 = list(range(200042, 200052))

NOISE_GRID = [
    (0.00, 0.00),
    (0.05, 0.25),
    (0.10, 0.50),
    (0.15, 0.75),
    (0.25, 1.25),
    (0.40, 2.00),
    (0.60, 3.00),
]

AGG_KEYS = (
    "zero_p975_f1",
    "zero_p975_precision",
    "zero_p975_recall",
    "fp_p975",
    "fpr_p975",
    "zero_p95_f1",
    "fp_p95",
    "fpr_p95",
    "auc_roc",
    "auc_pr_pi05",
    "matched_fpr025_recall",
    "matched_fpr05_recall",
    "recall_passive_single",
    "recall_cout_single",
    "recall_esrc_single",
    "recall_lout_single",
    "recall_esrl_single",
    "recall_rds1_single",
    "recall_multi_fault",
)


def _load_frozen_ssa_transformers(
    study_exp: Path,
    arch_cfg: Dict[str, Any],
    seeds: List[int],
) -> List[ContrastiveAutoencoder]:
    models: List[ContrastiveAutoencoder] = []
    for seed in seeds:
        ckpt = (
            study_exp
            / "ablation_transformer"
            / "physics_ssa_fixed_load"
            / f"seed_{seed}"
            / "checkpoints"
            / "best"
        )
        if not (ckpt / "autoencoder.weights.h5").exists():
            raise FileNotFoundError(f"Missing frozen SSA-Transformer checkpoint: {ckpt}")
        models.append(ContrastiveAutoencoder.load(str(ckpt), config=arch_cfg))
    return models


def _benchmark_transformer_latency_ms(
    model: ContrastiveAutoencoder,
    train_emb: np.ndarray,
    test_data: np.ndarray,
) -> Dict[str, float]:
    scorer = EmbeddingAnomalyScorer(train_emb, method="knn", k=5, normalize=True)
    # Warm-up
    _ = _get_embeddings_batched(model, test_data[:8], key="projection")
    # Batched throughput
    t0 = time.perf_counter()
    emb_b = _get_embeddings_batched(model, test_data, key="projection")
    _ = scorer.score(emb_b)
    batch_ms_per_sweep = (time.perf_counter() - t0) * 1000.0 / float(len(test_data))
    # Single-sample streaming latency (50 sweeps)
    n_stream = min(50, len(test_data))
    t1 = time.perf_counter()
    for i in range(n_stream):
        e1 = _get_embeddings_batched(model, test_data[i : i + 1], key="projection")
        _ = scorer.score(e1)
    stream_ms_per_sweep = (time.perf_counter() - t1) * 1000.0 / float(n_stream)
    return {
        "batch_ms_per_sweep": float(batch_ms_per_sweep),
        "stream_ms_per_sweep": float(stream_ms_per_sweep),
    }


def main() -> None:
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    data_dir = ROOT / "data" / "buck" / "buck_data_v2" / "dataset_02"
    frozen_exp = ROOT / "experiments" / "dataset_01_run_06_corrected"
    study_exp = ROOT / "experiments" / "dataset_02_mlwa_study"
    cache_dir = ROOT / "cache"
    out_dir = ROOT / "papers" / "results" / "mlwa_study_dataset02"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = prepare_or_load_stratified_dataset02(data_dir, study_exp, cache_dir)
    splits = dataset._splits
    freqs = np.asarray(dataset.frequencies, dtype=np.float64)
    test_y = np.asarray(dataset.test_labels, dtype=int)
    test_vars = [dataset._metadata[int(i)].variations for i in splits["test_idx"]]

    fv_y = np.asarray(dataset.fit_val_labels, dtype=int)
    fv_norm_mask = fv_y == 0
    fv_norm_clean = dataset.fit_val_data[fv_norm_mask]

    raw_tr = dataset._raw_data[splits["train_idx"]]
    raw_fvn = dataset._raw_data[splits["fit_val_idx"]][fv_norm_mask]
    raw_te = dataset._raw_data[splits["test_idx"]]

    pca_rank_99 = select_pca_rank_unsupervised(dataset.train_data, variance_threshold=0.99)
    print(f"Unsupervised PCA rank (99% healthy training variance): d = {pca_rank_99}")

    # =========================================================================
    # 1. Fit All Clean Comparators (Classical + Physical SSA Residual + Oracle)
    # =========================================================================
    print("\n=== [1] Clean Benchmark on dataset_02 (Including Physical SSA Residual) ===")
    ssa_spec = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    clean_detectors: Dict[str, Any] = {
        "ocsvm": OneClassSVMDetector(nu=0.05).fit(dataset.train_data),
        "raw_knn5": RawKNNDetector(n_neighbors=5).fit(dataset.train_data),
        "mahalanobis_ridge": MahalanobisDetector(ridge=1e-6).fit(dataset.train_data),
        "isolation_forest": IsolationForestDetector(n_estimators=200, seed=42).fit(dataset.train_data),
        "mahalanobis_lw": MahalanobisDetector(ridge=None).fit(dataset.train_data),
        "pca_var99": PCAReconstructionDetector(n_components=pca_rank_99, seed=42).fit(dataset.train_data),
        "pca_d8_retro": PCAReconstructionDetector(n_components=8, seed=42).fit(dataset.train_data),
        "pca_d10_retro": PCAReconstructionDetector(n_components=10, seed=42).fit(dataset.train_data),
        "ssa_residual_uniform": SSAManifoldResidualDetector(
            frequencies=freqs,
            converter=ssa_spec,
            preprocessor=dataset.preprocessor,
            weighting="uniform",
        ).fit(dataset.train_data),
        "ssa_residual_healthy_rms": SSAManifoldResidualDetector(
            frequencies=freqs,
            converter=ssa_spec,
            preprocessor=dataset.preprocessor,
            weighting="healthy_rms",
        ).fit(dataset.train_data),
    }

    clean_summary: Dict[str, Any] = {
        "dataset": "dataset_02",
        "pca_unsupervised_rank_99": int(pca_rank_99),
        "detectors": {},
        "latency_ms_per_sweep": {},
        "paired_tests": {},
    }
    clean_rows: List[Dict[str, Any]] = []
    clean_val_scores: Dict[str, np.ndarray] = {}

    for key, det in clean_detectors.items():
        t0 = time.perf_counter()
        s_val = det.score(fv_norm_clean)
        t1 = time.perf_counter()
        s_te = det.score(dataset.test_data)
        t2 = time.perf_counter()
        ms_per_sweep = (t2 - t1) * 1000.0 / float(len(dataset.test_data))
        clean_val_scores[key] = s_val
        ev = evaluate_detector_scores(s_val, s_te, test_y, test_vars)
        ev["detector_key"] = key
        ev["inference_ms_per_sweep"] = float(ms_per_sweep)
        clean_summary["detectors"][key] = ev
        clean_summary["latency_ms_per_sweep"][key] = float(ms_per_sweep)
        clean_rows.append(ev)
        print(
            f"  {key:26s} | F1={ev['zero_p975_f1']:.4f} AP05={ev['auc_pr_pi05']:.4f} "
            f"ROC={ev['auc_roc']:.4f} FP={ev['fp_p975']:2d}/100 "
            f"ESR_C={ev['recall_esrc_single']*100:5.1f}% ESR_L={ev['recall_esrl_single']*100:5.1f}% "
            f"Rds1={ev['recall_rds1_single']*100:5.1f}% ({ms_per_sweep:.3f} ms/sweep)"
        )

    # Supervised GBM reference (fixed probability threshold = 0.5)
    oracle = SupervisedOracleDetector(seed=42).fit_oracle(
        dataset.train_data, dataset.fit_val_data, dataset.fit_val_labels
    )
    t0 = time.perf_counter()
    s_oracle_te = oracle.score(dataset.test_data)
    oracle_ms = (time.perf_counter() - t0) * 1000.0 / float(len(dataset.test_data))
    ev_oracle = evaluate_detector_scores(
        val_norm_scores=np.zeros(10, dtype=np.float64),
        test_scores=s_oracle_te,
        test_labels=test_y,
        test_variations=test_vars,
        threshold_override=0.5,
    )
    ev_oracle["detector_key"] = "supervised_gbm"
    ev_oracle["inference_ms_per_sweep"] = float(oracle_ms)
    clean_summary["detectors"]["supervised_gbm"] = ev_oracle
    clean_summary["latency_ms_per_sweep"]["supervised_gbm"] = float(oracle_ms)
    clean_rows.append(ev_oracle)
    print(
        f"  {'supervised_gbm':26s} | F1={ev_oracle['zero_p975_f1']:.4f} "
        f"AP05={ev_oracle['auc_pr_pi05']:.4f} ROC={ev_oracle['auc_roc']:.4f} "
        f"FP={ev_oracle['fp_p975']:2d}/100 ({oracle_ms:.3f} ms/sweep)"
    )

    # Load 10 frozen SSA-Transformer checkpoints and precompute clean embeddings
    tf_cfg = json.loads((frozen_exp / "carla_transformer" / "model_config.json").read_text())
    ssa_models = _load_frozen_ssa_transformers(study_exp, tf_cfg, SEEDS_10)

    clean_tr_embs: List[np.ndarray] = []
    clean_fvn_embs: List[np.ndarray] = []
    tf_clean_evs: List[Dict[str, Any]] = []
    tf_clean_scores: List[np.ndarray] = []

    for seed, mdl in zip(SEEDS_10, ssa_models):
        tr_e = _get_embeddings_batched(mdl, dataset.train_data, key="projection")
        fvn_e = _get_embeddings_batched(mdl, fv_norm_clean, key="projection")
        te_e = _get_embeddings_batched(mdl, dataset.test_data, key="projection")
        clean_tr_embs.append(tr_e)
        clean_fvn_embs.append(fvn_e)

        scorer = EmbeddingAnomalyScorer(tr_e, method="knn", k=5, normalize=True)
        s_val = scorer.score(fvn_e)
        s_te = scorer.score(te_e)
        tf_clean_scores.append(s_te)
        ev = evaluate_detector_scores(s_val, s_te, test_y, test_vars)
        ev["detector_key"] = "carla_transformer_ssa"
        ev["seed"] = seed
        tf_clean_evs.append(ev)

    tf_lat = _benchmark_transformer_latency_ms(ssa_models[0], clean_tr_embs[0], dataset.test_data)
    clean_summary["latency_ms_per_sweep"]["carla_transformer_ssa"] = tf_lat
    clean_summary["detectors"]["carla_transformer_ssa"] = {
        k: _agg([float(e[k]) for e in tf_clean_evs]) for k in AGG_KEYS
    }
    clean_summary["detectors"]["carla_transformer_ssa"]["fp_p975_min"] = int(
        min(e["fp_p975"] for e in tf_clean_evs)
    )
    clean_summary["detectors"]["carla_transformer_ssa"]["fp_p975_max"] = int(
        max(e["fp_p975"] for e in tf_clean_evs)
    )

    for comp_key in ("mahalanobis_lw", "ssa_residual_uniform", "ssa_residual_healthy_rms", "pca_var99"):
        clean_summary["paired_tests"][f"tf_ssa_vs_{comp_key}"] = {
            m: paired_sign_flip_test(
                [float(e[m]) for e in tf_clean_evs],
                [float(clean_summary["detectors"][comp_key][m])] * len(tf_clean_evs),
            )
            for m in ("zero_p975_f1", "auc_pr_pi05", "auc_roc")
        }

    tf_f1_mean = clean_summary["detectors"]["carla_transformer_ssa"]["zero_p975_f1"]["mean"]
    tf_ap_mean = clean_summary["detectors"]["carla_transformer_ssa"]["auc_pr_pi05"]["mean"]
    print(
        f"  {'carla_transformer_ssa(10)':26s} | F1={tf_f1_mean:.4f} AP05={tf_ap_mean:.4f} "
        f"FP={clean_summary['detectors']['carla_transformer_ssa']['fp_p975_min']}.."
        f"{clean_summary['detectors']['carla_transformer_ssa']['fp_p975_max']}/100 "
        f"(batch {tf_lat['batch_ms_per_sweep']:.3f} / stream {tf_lat['stream_ms_per_sweep']:.3f} ms/sweep)"
    )

    # Save clean benchmark outputs
    _write_csv(out_dir / "physical_residual_and_benchmark_full.csv", clean_rows)
    _write_csv(out_dir / "carla_transformer_10seed_clean_replay.csv", tf_clean_evs)
    (out_dir / "physical_residual_and_benchmark_full.json").write_text(
        json.dumps(clean_summary, indent=2) + "\n"
    )

    # =========================================================================
    # 2. Seven-Level FRA Noise Sweep: FROZEN vs. RECALIBRATED Protocols
    # =========================================================================
    print("\n=== [2] 7-Level FRA Noise Sweep: Frozen vs. Recalibrated ===")
    noise_feature_keys = (
        "ssa_residual_uniform",
        "ssa_residual_healthy_rms",
        "mahalanobis_lw",
        "pca_var99",
        "pca_d8_retro",
        "pca_d10_retro",
        "raw_knn5",
    )

    noise_rows: List[Dict[str, Any]] = []
    noise_summary: Dict[str, Any] = {
        "noise_levels": [],
        "frozen": {},
        "recalibrated": {},
        "noisy_refit_recalibrated": {},
    }

    for idx_n, (sig_db, sig_deg) in enumerate(NOISE_GRID):
        lbl = f"{sig_db:.2f}dB_{sig_deg:.2f}deg"
        noise_summary["noise_levels"].append(
            {"sigma_db": sig_db, "sigma_deg": sig_deg, "key": lbl}
        )
        print(f"\n--- Noise level {lbl} ---")
        if sig_db == 0.0:
            tr_n = dataset.train_data
            fvn_n = fv_norm_clean
            te_n = dataset.test_data
        else:
            tr_n = dataset.preprocessor.transform(
                inject_fra_measurement_noise(raw_tr, sig_db, sig_deg, seed=500 + idx_n * 10 + 1)
            )
            fvn_n = dataset.preprocessor.transform(
                inject_fra_measurement_noise(raw_fvn, sig_db, sig_deg, seed=500 + idx_n * 10 + 2)
            )
            te_n = dataset.preprocessor.transform(
                inject_fra_measurement_noise(raw_te, sig_db, sig_deg, seed=500 + idx_n * 10 + 3)
            )

        # Clean-fitted feature detectors + physical SSA residual detectors
        for dkey in noise_feature_keys:
            pair = evaluate_feature_detector_noise_pair(
                detector=clean_detectors[dkey],
                val_clean=fv_norm_clean,
                val_noisy=fvn_n,
                test_noisy=te_n,
                test_labels=test_y,
                test_variations=test_vars,
                val_clean_scores=clean_val_scores[dkey],
            )
            for proto in ("frozen", "recalibrated"):
                ev = pair[proto]
                noise_rows.append(
                    {
                        "protocol": proto,
                        "detector_key": dkey,
                        "seed": 0,
                        "sigma_db": sig_db,
                        "sigma_deg": sig_deg,
                        **ev,
                    }
                )
                noise_summary[proto].setdefault(dkey, {})[lbl] = ev
            print(
                f"  {dkey:24s} | FROZEN F1={pair['frozen']['zero_p975_f1']:.4f} "
                f"(FP={pair['frozen']['fp_p975']:3d}) | RECAL F1={pair['recalibrated']['zero_p975_f1']:.4f} "
                f"(FP={pair['recalibrated']['fp_p975']:2d}) | AP05={pair['frozen']['auc_pr_pi05']:.4f}"
            )

        # Noisy-refit PCA controls (d=4 zero-label and d=8 retrospective)
        for d_val, d_name in ((pca_rank_99, "pca_var99_noisyrefit"), (8, "pca_d8_noisyrefit")):
            pca_nf = PCAReconstructionDetector(n_components=d_val, seed=42).fit(tr_n)
            ev_nf = evaluate_detector_scores(
                pca_nf.score(fvn_n), pca_nf.score(te_n), test_y, test_vars
            )
            noise_rows.append(
                {
                    "protocol": "noisy_refit_recalibrated",
                    "detector_key": d_name,
                    "seed": 0,
                    "sigma_db": sig_db,
                    "sigma_deg": sig_deg,
                    **ev_nf,
                }
            )
            noise_summary["noisy_refit_recalibrated"].setdefault(d_name, {})[lbl] = ev_nf

        # 10-seed CARLA-Transformer (SSA): frozen bank+threshold vs recalibrated bank+threshold
        tf_frozen_list: List[Dict[str, Any]] = []
        tf_recal_list: List[Dict[str, Any]] = []
        for seed, mdl, tr_c_e, fvn_c_e in zip(
            SEEDS_10, ssa_models, clean_tr_embs, clean_fvn_embs
        ):
            pair_tf = evaluate_embedding_model_noise_pair(
                embed_fn=lambda arr, m=mdl: _get_embeddings_batched(m, arr, key="projection"),
                train_clean_emb=tr_c_e,
                val_clean_emb=fvn_c_e,
                train_noisy=tr_n,
                val_noisy=fvn_n,
                test_noisy=te_n,
                test_labels=test_y,
                test_variations=test_vars,
                k=5,
                normalize=True,
            )
            tf_frozen_list.append(pair_tf["frozen"])
            tf_recal_list.append(pair_tf["recalibrated"])
            for proto, ev in pair_tf.items():
                noise_rows.append(
                    {
                        "protocol": proto,
                        "detector_key": "carla_transformer_ssa",
                        "seed": seed,
                        "sigma_db": sig_db,
                        "sigma_deg": sig_deg,
                        **ev,
                    }
                )

        for proto, ev_list in (("frozen", tf_frozen_list), ("recalibrated", tf_recal_list)):
            agg_block = {m: _agg([float(x[m]) for x in ev_list]) for m in AGG_KEYS}
            noise_summary[proto].setdefault("carla_transformer_ssa", {})[lbl] = agg_block

        f_f1 = noise_summary["frozen"]["carla_transformer_ssa"][lbl]["zero_p975_f1"]["mean"]
        f_fp = noise_summary["frozen"]["carla_transformer_ssa"][lbl]["fp_p975"]["mean"]
        r_f1 = noise_summary["recalibrated"]["carla_transformer_ssa"][lbl]["zero_p975_f1"]["mean"]
        r_fp = noise_summary["recalibrated"]["carla_transformer_ssa"][lbl]["fp_p975"]["mean"]
        f_ap = noise_summary["frozen"]["carla_transformer_ssa"][lbl]["auc_pr_pi05"]["mean"]
        print(
            f"  {'carla_transformer_ssa':24s} | FROZEN F1={f_f1:.4f} (FP={f_fp:4.1f}) | "
            f"RECAL F1={r_f1:.4f} (FP={r_fp:4.1f}) | FROZEN AP05={f_ap:.4f}"
        )

    _write_csv(out_dir / "fra_noise_frozen_vs_recalibrated.csv", noise_rows)
    (out_dir / "fra_noise_frozen_vs_recalibrated.json").write_text(
        json.dumps(noise_summary, indent=2) + "\n"
    )
    print(f"\nSaved all revision control results to {out_dir}")
    keras.backend.clear_session()


if __name__ == "__main__":
    main()
