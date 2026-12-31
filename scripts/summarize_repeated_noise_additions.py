#!/usr/bin/env python3
"""Additions to Study 2b that need no new network (``docs/MLWA_COMMENT_STUDIES.md``, Deviations).

- PCA with eight components refitted on every noisy training realization;
- detection of the guard-band faults of the new units, from the scores already saved;
- spread over seeds of the network, from ``repeated_noise.csv``.

    uv run python scripts/summarize_repeated_noise_additions.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import mlwa_comment_studies as S  # noqa: E402
from scripts.run_reserved_calibration import COMPARATORS, groups  # noqa: E402


def over_realizations(values: List[float]) -> Dict[str, float]:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "sd_over_realizations": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def pca_refit(d: Dict[str, Any], repeats: int) -> Dict[str, Any]:
    """PCA (d=8) and its threshold fitted on the noisy healthy sweeps of each realization."""
    from src.evaluation.baselines import PCAReconstructionDetector

    std = d["preprocessor"].transform
    raw = {"train": d["raw"][d["train_idx"]], "val": d["raw"][d["val_scoring_idx"]], "test": d["raw"][d["test_idx"]]}
    _, healthy, fault, modes = groups(d)["benchmark"]
    out = {}
    for level in S.NOISE_LEVELS:
        rows = []
        for r in range(repeats):
            x = {p: std(S.noisy(v, level, r, p)) for p, v in raw.items()}
            det = PCAReconstructionDetector(n_components=8, seed=42).fit(x["train"])
            scores = det.score(x["test"])
            rows.append({**S.rates(scores > S.threshold(det.score(x["val"])), healthy, fault, modes),
                         "ap05": S.average_precision(scores, healthy, fault)})
        out[f"{level[0]:.2f}"] = {m: over_realizations([row[m] for row in rows])
                                  for m in ("f1", "false_alarms_pct", "recall", "ap05")}
    return out


def guard_band(d: Dict[str, Any], base: Path) -> Dict[str, Any]:
    """Recall on the guard-band faults at the main noise level (networks averaged per realization)."""
    sel = d["cohort_stratum"] == "intermediate_single"
    if not sel.any():
        raise ValueError("No guard-band sweeps in the new units")
    masks = {"all": sel, **{m: sel & (d["cohort_fault"] == m) for m in S.FAULTS}}
    level = S.NOISE_LEVELS.index(S.MAIN_NOISE)
    out: Dict[str, Any] = {}
    for method in ("transformer", *COMPARATORS):
        found: Dict[tuple, List[np.ndarray]] = defaultdict(list)
        for seed in (S.SEEDS_10 if method == "transformer" else (0,)):
            with np.load(base / "noise" / f"{method}_{seed}.npz") as z:
                own = "recal" if f"{level}/recal/cohort" in z.files else "frozen"
                frozen = z[f"{level}/frozen/cohort"] > S.threshold(z["clean/val"])
                tau = np.percentile(z[f"{level}/{own}/val"], S.QUANTILE, axis=1)
                recal = z[f"{level}/{own}/cohort"] > tau[:, None]
            for protocol, pred in (("frozen", frozen), ("recalibrated", recal)):
                for name, mask in masks.items():
                    found[protocol, name].append(pred[:, mask].mean(1))
        for (protocol, name), v in found.items():
            out.setdefault(protocol, {}).setdefault(method, {})[name] = over_realizations(np.mean(v, 0))
    return out


def network_by_seed(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """Mean over realizations of every seed, and its SD over seeds."""
    cells: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["method"] == "transformer":
            for m in ("f1", "false_alarms_pct", "ap05"):
                key = (row["sweeps"], row["protocol"], f"{float(row['sigma_db']):.2f}", m)
                cells[key][row["seed"]].append(float(row[m]))
    out: Dict[str, Any] = {}
    for (sweeps, protocol, level, m), seeds in cells.items():
        v = np.array([np.mean(x) for x in seeds.values()])
        out.setdefault(sweeps, {}).setdefault(protocol, {}).setdefault(level, {})[m] = {
            "mean": float(v.mean()), "sd_over_seeds": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise-repeats", type=int, default=30)
    ap.add_argument("--runs", type=Path, default=S.RUNS / "reserved_calibration")
    ap.add_argument("--results", type=Path, default=S.RESULTS)
    a = ap.parse_args()
    d = S.load_benchmark()
    with (a.results / "repeated_noise.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    S.write_json(a.results / "repeated_noise_additions.json",
                 {"noise_repeats": a.noise_repeats, "pca_d8_refit": pca_refit(d, a.noise_repeats),
                  "guard_band": guard_band(d, a.runs), "network_by_seed": network_by_seed(rows)})


if __name__ == "__main__":
    main()
