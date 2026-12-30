#!/usr/bin/env python3
"""Model-accuracy, load-scaling and perturbation-size checks quoted in the MLWA paper.

Reads the archived sweeps only (no training, no PSIM) and writes
``papers/results/mlwa_study_dataset02/model_checks.json``:

- relative error of the averaged model by frequency band and at the last two points;
- share of those two points in the frequency-weighted residual, and the physical fit
  repeated without them (exploratory, one noise realization);
- nominal damping at 2 and 8 ohm, and errors of the simplified models;
- size of single high-side-switch and inductor-ESR faults by load and band;
- size distribution of both negative generators at the encoder input.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_dataset02_mlwa_benchmark import prepare_or_load_stratified_dataset02  # noqa: E402
from src.data.anomaly_injection import AnomalyInjector  # noqa: E402
from src.data.physics_anomaly import (  # noqa: E402
    BuckConverter,
    PhysicsAnomalyInjector,
    available_fault_modes,
)
from src.evaluation.fault_analysis import inject_fra_measurement_noise  # noqa: E402
from src.evaluation.physical_residual import (  # noqa: E402
    PARAM_NAMES,
    SSAManifoldResidualDetector,
    evaluate_buck_ssa_response,
)

DATA = ROOT / "data" / "buck" / "buck_data_v2"
OUT = ROOT / "papers" / "results" / "mlwa_study_dataset02" / "model_checks.json"
NOMINAL = BuckConverter(include_parasitic_drop=True, rds_low=0.0)


def to_complex(polar: np.ndarray) -> np.ndarray:
    return 10.0 ** (polar[..., 0] / 20.0) * np.exp(1j * np.deg2rad(polar[..., 1]))


def relative_error(model: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Norm of the complex error over the norm of the reference, per sweep."""
    return np.linalg.norm(model - reference, axis=-1) / np.linalg.norm(reference, axis=-1)


def last_points_share(residual: np.ndarray, n_last: int = 2) -> np.ndarray:
    """Fraction of the squared residual carried by the last ``n_last`` frequencies."""
    energy = np.abs(residual) ** 2
    return energy[..., -n_last:].sum(-1) / energy.sum(-1)


def damping_ratio(load: float) -> float:
    """Damping ratio of the averaged model with nominal components."""
    c = NOMINAL
    rs = c.esr_ind + c.duty * c.rds
    a0 = load + rs
    a1 = c.inductance + c.capacitance * (rs * (load + c.esr_cap) + load * c.esr_cap)
    a2 = c.inductance * c.capacitance * (load + c.esr_cap)
    return float(a1 / (2.0 * np.sqrt(a0 * a2)))


def band_errors(f: np.ndarray, h: np.ndarray, mult: np.ndarray) -> Dict[str, Any]:
    omega = 2 * np.pi * f
    g = np.stack([evaluate_buck_ssa_response(m, omega, NOMINAL) for m in mult])
    high = f >= 20e3
    inner = high & (f < f[-2])
    s = 1j * omega
    c, rc, ind, rl, r1, r = (mult * [NOMINAL.capacitance, NOMINAL.esr_cap, NOMINAL.inductance,
                                     NOMINAL.esr_ind, NOMINAL.rds, NOMINAL.load]).T[..., None]
    lossless = NOMINAL.vin / (1 + s * ind / r + s**2 * ind * c)
    ideal_gain = NOMINAL.vin * (1 + s * c * rc) / (
        1 + s * (ind / r + c * rc + c * (rl + r1)) + s**2 * ind * c)
    pct = lambda model, sel=slice(None): float(  # noqa: E731
        100 * np.median(relative_error(model[:, sel], h[:, sel])))
    return {
        "full_band_pct": pct(g), "band_20_50khz_pct": pct(g, high), "n_20_50khz": int(high.sum()),
        "band_20_50khz_without_last_two_pct": pct(g, inner),
        "last_two_hz": f[-2:].tolist(),
        "last_two_pct": (100 * np.median(np.abs(g / h - 1)[:, -2:], axis=0)).tolist(),
        "below_20khz_pct": pct(g, ~high),
        "ideal_static_gain_pct": pct(ideal_gain), "all_losses_removed_pct": pct(lossless),
    }


def trimmed_fits(ds: Any) -> Dict[str, Any]:
    raw, sp = ds._raw_data, ds._splits
    val = raw[sp["fit_val_idx"]][np.asarray(sp["fit_val_labels"]) == 0]
    test, y = raw[sp["test_idx"]], np.asarray(sp["test_labels"])
    # Same realization as the archived 0.15 dB level of the noise study.
    noisy_test = inject_fra_measurement_noise(test, 0.15, 0.75, seed=533)
    f = np.asarray(ds.frequencies, float)
    feats = lambda p: np.stack([to_complex(p).real, to_complex(p).imag], -1)  # noqa: E731
    out: Dict[str, Any] = {}
    for weighting in ("uniform", "healthy_rms"):
        for n in (len(f), len(f) - 2):
            det = SSAManifoldResidualDetector(f[:n], weighting=weighting)
            det.fit(feats(raw[sp["train_idx"]])[:, :n])
            tau = float(np.percentile(det.score(feats(val)[:, :n]), 97.5))
            details = det.score_with_details(feats(test)[:, :n])
            pred = np.array([d.score for d in details]) > tau
            tp, fp = int(pred[y == 1].sum()), int(pred[y == 0].sum())
            noisy_fp = int((det.score(feats(noisy_test[y == 0])[:, :n]) > tau).sum())
            row = {"threshold": tau, "f1": 2 * tp / (tp + fp + int(y.sum())), "fp_clean": fp,
                   "fp_frozen_015db": noisy_fp}
            if n == len(f):
                res = np.stack([d.predicted_h for d in details]) - to_complex(test)
                row["last_two_share_healthy_pct"] = float(
                    100 * np.median(last_points_share(res * det._weights_re)[y == 0]))
            out[f"{weighting}_{n}"] = row
    return out


def fault_size_by_load() -> Dict[str, Any]:
    d = DATA / "dataset_03_paired_ratio_audit"
    rows = list(csv.DictReader((d / "cohort_metadata.csv").open(encoding="utf-8-sig")))
    read = lambda r: np.loadtxt(d / "txts" / r["filename"], skiprows=1)  # noqa: E731
    anchors = {r["pair_group"]: read(r) for r in rows if r["role"] == "anchor"}
    out: Dict[str, Any] = {}
    for mode in ("Esr_L", "Rds_1"):
        for load in (2.0, 4.0, 8.0):
            low, full = [], []
            for r in rows:
                if (r["role"], r["fault_component"]) != ("paired_fault", mode) or float(
                        r["load_ohm"]) != load or r["severity_tier"] not in ("moderate", "severe"):
                    continue
                a, x = anchors[r["pair_group"]], read(r)
                h0, h1, sel = to_complex(a[:, 1:]), to_complex(x[:, 1:]), a[:, 0] <= 400.0
                full.append(relative_error(h1, h0))
                low.append(relative_error(h1[sel], h0[sel]))
            out[f"{mode}_{load:g}ohm"] = {"n": len(full), "dc_100_400hz_pct": float(100 * np.median(low)),
                                          "full_sweep_pct": float(100 * np.median(full))}
    return out


def negative_sizes(ds: Any, draws: int = 30) -> Dict[str, Any]:
    """Norm of the change in the 202 standardized inputs, equal weight per operation."""
    x = np.asarray(ds.train_data, dtype=np.float64)
    np.random.seed(20261230)
    heuristic = AnomalyInjector()
    physics = PhysicsAnomalyInjector(ds.frequencies, scaler=ds.preprocessor.scaler,
                                     converter=NOMINAL, seed=20261230)
    norms: Dict[str, Dict[str, np.ndarray]] = {"heuristic": {}, "ssa_ratio": {}}
    for key, inj, ops in (("heuristic", heuristic, list(heuristic.generators)),
                          ("ssa_ratio", physics, available_fault_modes())):
        for op in ops:
            norms[key][getattr(op, "value", op)] = np.array(
                [np.linalg.norm(inj.inject(s, op)[0] - s) for s in x for _ in range(draws)])
    out: Dict[str, Any] = {}
    for key, by_op in norms.items():
        pooled = np.concatenate(list(by_op.values()))
        out[key] = {"n": int(pooled.size), "median": float(np.median(pooled)),
                    "p95": float(np.percentile(pooled, 95)),
                    "median_by_operation": {k: float(np.median(v)) for k, v in by_op.items()}}
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:  # the split is deterministic (seed 102)
        ds = prepare_or_load_stratified_dataset02(DATA / "dataset_02", Path(tmp) / "exp", Path(tmp) / "cache")
        f = np.asarray(ds.frequencies, float)
        mult = np.array([[1 + float(m.variations.get(k, 0.0)) / 100 for k in PARAM_NAMES]
                         for m in ds._metadata])
        result: Dict[str, Any] = {
            "model_error": band_errors(f, to_complex(ds._raw_data), mult),
            "damping_ratio": {f"{r}ohm": damping_ratio(float(r)) for r in (2, 8)},
            "fit_with_and_without_last_two_points": trimmed_fits(ds),
            "fault_size_by_load": fault_size_by_load(),
            "negative_size": negative_sizes(ds),
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
