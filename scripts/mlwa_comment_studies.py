"""Shared pieces of the two studies added for the MLWA submission.

- One data split, one noise bank and one scoring rule for every method.
- A trainer in which only the negatives differ between arms: the random stream that
  shuffles the sweeps and draws the benign variants is isolated from the negatives.
- Compact storage (encoder and projection weights, scores of every sweep) and resuming.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "buck" / "buck_data_v2"
ARCHIVE = ROOT / "experiments" / "dataset_02_mlwa_study"
RUNS = ROOT / "experiments" / "mlwa_comment_studies"
RESULTS = ROOT / "papers" / "results" / "mlwa_study_dataset02"

SEEDS_10 = tuple(range(200042, 200052))
NOISE_LEVELS = ((0.05, 0.25), (0.10, 0.50), (0.15, 0.75), (0.25, 1.25), (0.40, 2.00), (0.60, 3.00))
MAIN_NOISE = (0.15, 0.75)
QUANTILE = 97.5
FAULTS = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1")
#: Main split of the operating range (as in the paper) and a finer one.
LOAD_BANDS = {"2-4": (2.0, 4.0), "4-8": (4.0, 8.001)}
LOAD_BANDS_FINE = {"2-3": (2.0, 3.0), "3-4": (3.0, 4.0), "4-6": (4.0, 6.0), "6-8": (6.0, 8.001)}

#: Archived encoder configuration (dataset_01_run_06_corrected/carla_transformer).
ARCH: Dict[str, Any] = {
    "encoder_type": "transformer", "latent_dim": 128, "projection_dim": 128,
    "encoder_filters": [64, 128], "encoder_units": [512, 256, 128], "kernel_size": 5,
    "num_heads": 4, "dropout_rate": 0.0,
}
OPTIM = {"learning_rate": 5e-05, "reconstruction_weight": 5.0, "contrastive_weight": 0.5,
         "temperature": 0.1, "batch_size": 64, "patience": 25}


# --------------------------------------------------------------------------- data
def load_benchmark() -> Dict[str, Any]:
    """Raw sweeps, archived split and metadata of the benchmark and the new units."""
    from scripts.run_dataset02_mlwa_benchmark import prepare_or_load_stratified_dataset02
    from scripts.run_mlwa_psim_validation import _load_cohort_with_metadata, _row_to_variations

    ds = prepare_or_load_stratified_dataset02(DATA / "dataset_02", ARCHIVE, ROOT / "cache")
    sp = ds._splits
    normal = np.asarray(sp["fit_val_labels"], int) == 0
    var = [m.variations for m in ds._metadata]
    rows, cohort = _load_cohort_with_metadata(DATA / "dataset_03_independent")
    load = np.array([4.0 * (1 + float(v.get("Rout", 0.0)) / 100) for v in var])
    test = np.asarray(sp["test_idx"])
    return {
        "frequencies": np.asarray(ds.frequencies, float), "raw": np.asarray(ds._raw_data, float),
        "preprocessor": ds.preprocessor, "load": load,
        "train_idx": np.asarray(sp["train_idx"]), "val_idx": np.asarray(sp["val_idx"]),
        "val_scoring_idx": np.asarray(sp["fit_val_idx"])[normal], "test_idx": test,
        "test_y": np.asarray(sp["test_labels"], int), "test_var": [var[i] for i in test],
        "cohort_raw": np.asarray(cohort, float), "cohort_rows": rows,
        "cohort_stratum": np.array([r["stratum"] for r in rows]),
        "cohort_load": np.array([float(r["load_ohm"]) for r in rows]),
        "cohort_fault": np.array([r["fault_component"] for r in rows]),
        "cohort_var": [_row_to_variations(r) for r in rows],
    }


def fit_preprocessor(raw: np.ndarray) -> Any:
    from src.data.preprocessor import DataPreprocessor

    return DataPreprocessor(normalization_method="standard", use_real_imag=True).fit(raw)


def noisy(raw: np.ndarray, level: Tuple[float, float], repeat: int, part: str) -> np.ndarray:
    """One realization of a noise bank that depends only on (level, repeat, part)."""
    from src.evaluation.fault_analysis import inject_fra_measurement_noise

    key = [35, NOISE_LEVELS.index(level), int(repeat), ("train", "val", "test", "cohort").index(part)]
    return inject_fra_measurement_noise(raw, *level, rng=np.random.default_rng(key))


# ----------------------------------------------------------------------- training
class _IsolatedHeuristic:
    """Heuristic operations drawn from their own copy of the global NumPy stream."""

    def __init__(self, injector: Any, seed: int) -> None:
        self.injector = injector
        self.state = np.random.RandomState(np.random.MT19937(np.random.SeedSequence([seed, 9173]))).get_state()

    def inject(self, data: np.ndarray, *args: Any) -> Any:
        shared = np.random.get_state()
        np.random.set_state(self.state)
        try:
            return self.injector.inject(data, *args)
        finally:
            self.state = np.random.get_state()
            np.random.set_state(shared)


def nominal_converter() -> Any:
    from src.data.physics_anomaly import BuckConverter

    return BuckConverter(include_parasitic_drop=True, rds_low=0.0)


def make_injector(arm: str, seed: int, frequencies: np.ndarray, scaler: Any) -> Any:
    from src.data.anomaly_injection import AnomalyConfig, AnomalyInjector
    from src.data.matched_perturbation import MatchedSmoothInjector
    from src.data.physics_anomaly import PhysicsAnomalyInjector

    if arm == "physical":
        return PhysicsAnomalyInjector(frequencies, scaler=scaler, converter=nominal_converter(), seed=seed)
    if arm == "matched":
        return MatchedSmoothInjector(frequencies, scaler=scaler, converter=nominal_converter(), seed=seed)
    if arm == "heuristic":
        return _IsolatedHeuristic(AnomalyInjector(config=AnomalyConfig(anomaly_prob=1.0)), seed)
    raise ValueError(f"Unknown arm: {arm}")


def weights_sha(arrays: Iterable[np.ndarray]) -> str:
    """Same digest as the archived ``training_provenance.json`` files."""
    digest = hashlib.sha256()
    for value in arrays:
        arr = np.ascontiguousarray(np.asarray(value))
        digest.update(str(tuple(arr.shape)).encode("ascii"))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def build_model() -> Any:
    from src.models.contrastive_ae import ContrastiveAutoencoder

    model = ContrastiveAutoencoder(input_shape=(101, 2), **ARCH)
    model.build()
    return model


def train_network(arm: str, seed: int, train_x: np.ndarray, stop_x: np.ndarray, frequencies: np.ndarray,
                  scaler: Any, out: Path, epochs: int = 150) -> Any:
    """Train (or reload) one network; identical to the archived protocol except the streams."""
    import keras

    from src.training.carla_trainer import CARLAConfig, CARLATrainer

    done, prov_file = out / "weights.npz", out / "provenance.json"
    if done.exists() and prov_file.exists():
        return load_network(out)

    class Trainer(CARLATrainer):
        best: Any = None

        def save_checkpoint(self, name: str = "checkpoint") -> None:  # keep the best epoch in memory
            if name == "best":
                self.best = (self.model.autoencoder.get_weights(), self.model.projection_head.get_weights())

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    cfg = CARLAConfig(epochs=epochs, seed=seed, anomaly_ratio=1.0, use_physics_anomalies=arm != "heuristic",
                      resume_from_latest=False, scoring_method="knn", k_neighbors=5, early_stopping=True,
                      save_best_only=True, checkpoint_dir=str(out / "unused"), log_dir=str(out / "logs"), **OPTIM)
    trainer = Trainer(cfg, experiment_name=f"{arm}_{seed}")
    trainer.create_model(input_shape=tuple(train_x.shape[1:]), **ARCH)
    model = trainer.model
    initial = weights_sha(model.autoencoder.get_weights() + model.projection_head.get_weights())
    trainer.set_physics_context(frequencies=frequencies, scaler=scaler, use_real_imag=True,
                                converter_spec=nominal_converter())
    trainer.setup_training()
    trainer.anomaly_injector = make_injector(arm, seed, frequencies, scaler)
    start = time.perf_counter()
    history = trainer.train(train_x, stop_x, verbose=0)
    model.autoencoder.set_weights(trainer.best[0])
    model.projection_head.set_weights(trainer.best[1])
    prov = {
        "arm": arm, "seed": seed, "initial_weights_sha256": initial,
        "best_weights_sha256": weights_sha(trainer.best[0] + trainer.best[1]),
        "epochs_trained": len(history["loss"]), "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "max_epochs": epochs, "training_seconds": time.perf_counter() - start,
        "injector_stats": getattr(trainer.anomaly_injector, "stats", None),
        "val_loss": [float(v) for v in history["val_loss"]],
    }
    arrays = {f"encoder_{i:03d}": w for i, w in enumerate(model.encoder.get_weights())}
    arrays.update({f"projection_{i:03d}": w for i, w in enumerate(model.projection_head.get_weights())})
    tmp = out / "weights.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, done)
    prov_file.write_text(json.dumps(prov, indent=1) + "\n")
    return model


def load_network(path: Path) -> Any:
    model = build_model()
    with np.load(path / "weights.npz") as z:
        for name, part in (("encoder", model.encoder), ("projection", model.projection_head)):
            part.set_weights([z[k] for k in sorted(z.files) if k.startswith(name)])
    return model


def load_archived(seed: int, arm: str = "physics_ssa_fixed_load") -> Any:
    from src.models.contrastive_ae import ContrastiveAutoencoder

    path = ARCHIVE / "ablation_transformer" / arm / f"seed_{seed}" / "checkpoints" / "best"
    return ContrastiveAutoencoder.load(str(path), config={"input_shape": [101, 2], **ARCH})


# ------------------------------------------------------------------------ scoring
def embed(model: Any, x: np.ndarray) -> np.ndarray:
    from scripts.run_dataset02_mlwa_benchmark import _get_embeddings_batched

    return _get_embeddings_batched(model, x, key="projection", batch_size=512)


def knn(bank: np.ndarray) -> Any:
    from src.inference.scoring import EmbeddingAnomalyScorer

    return EmbeddingAnomalyScorer(bank, method="knn", k=5, normalize=True)


def threshold(scores: np.ndarray) -> float:
    return float(np.percentile(scores, QUANTILE))


def rates(pred: np.ndarray, healthy: np.ndarray, fault: np.ndarray, modes: Sequence[str]) -> Dict[str, float]:
    """F1, false alarms per 100 healthy sweeps and recall (overall and per isolated mode)."""
    pred = np.asarray(pred, bool)
    tp, fp = int(pred[fault].sum()), int(pred[healthy].sum())
    out = {"f1": 2 * tp / max(tp + fp + int(fault.sum()), 1), "recall": tp / max(int(fault.sum()), 1),
           "false_alarms_pct": 100.0 * fp / max(int(healthy.sum()), 1)}
    modes = np.asarray(modes)
    for m in FAULTS:
        sel = fault & (modes == m)
        out[f"recall_{m}"] = float(pred[sel].mean()) if sel.any() else float("nan")
    return out


def isolated_modes(variations: Sequence[Dict[str, float]]) -> np.ndarray:
    from scripts.run_dataset02_mlwa_benchmark import _active_fault_components

    active = [_active_fault_components(v) for v in variations]
    return np.array([a[0] if len(a) == 1 else ("several" if a else "none") for a in active])


def average_precision(scores: np.ndarray, healthy: np.ndarray, fault: np.ndarray) -> float:
    from src.evaluation.fault_analysis import compute_prevalence_adjusted_prauc

    keep = healthy | fault
    return compute_prevalence_adjusted_prauc(fault[keep].astype(int), scores[keep], 0.05)


def ppv(recall: float, fpr: float, prevalence: float = 0.05) -> float:
    den = prevalence * recall + (1 - prevalence) * fpr
    return prevalence * recall / den if den > 0 else float("nan")


# ------------------------------------------------------------------------ running
def _init_worker(threads: int) -> None:
    os.environ.update({"TF_NUM_INTRAOP_THREADS": str(threads), "TF_NUM_INTEROP_THREADS": "1",
                       "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "3"})
    import logging

    logging.disable(logging.INFO)
    os.nice(5)


def run_tasks(function: Callable[..., Any], tasks: List[tuple], workers: int, threads: int) -> List[Any]:
    """Run independent tasks in fresh processes; results come back in task order."""
    with get_context("spawn").Pool(workers, _init_worker, (threads,), maxtasksperchild=4) as pool:
        handles = [pool.apply_async(function, t) for t in tasks]
        return [h.get() for h in handles]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)
