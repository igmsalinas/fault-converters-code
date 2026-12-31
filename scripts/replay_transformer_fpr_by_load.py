#!/usr/bin/env python3
"""Replay the ten archived SSA-ratio Transformers and compare false alarms by load interval.

The published independent-cohort audit archives per-sweep decisions, but the main test
split archives only totals. This script recomputes both from the archived weights, so the
load pattern can be compared between two sets of healthy units. Nothing is trained.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "papers" / "results" / "mlwa_study_dataset02" / "transformer_fpr_by_load.json"
SEEDS = range(200042, 200052)
NOMINAL_LOAD_OHM = 4.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="folder with split_indices.npz and ablation_transformer/")
    parser.add_argument("--config", type=Path, required=True, help="archived Transformer model_config.json")
    args = parser.parse_args()

    from scripts.run_dataset02_mlwa_benchmark import (
        _get_embeddings_batched,
        prepare_or_load_stratified_dataset02,
    )
    from src.inference.scoring import EmbeddingAnomalyScorer
    from src.models.contrastive_ae import ContrastiveAutoencoder

    with tempfile.TemporaryDirectory() as tmp:
        ds = prepare_or_load_stratified_dataset02(
            ROOT / "data/buck/buck_data_v2/dataset_02", Path(tmp) / "e", Path(tmp) / "c"
        )
    split = ds._splits
    archived_split = np.load(args.weights / "split_indices.npz")
    for key in ("train_idx", "fit_val_idx", "test_idx"):
        if not np.array_equal(archived_split[key], split[key]):
            raise ValueError(f"Rebuilt split differs from the archived one: {key}")

    loads = np.array([NOMINAL_LOAD_OHM * (1 + m.variations.get("Rout", 0) / 100) for m in ds._metadata])
    y_test = np.asarray(split["test_labels"])
    healthy_val = ds.fit_val_data[np.asarray(split["fit_val_labels"]) == 0]
    test_loads = loads[split["test_idx"]][y_test == 0]

    ind_dir = ROOT / "data/buck/buck_data_v2/dataset_03_independent"
    with (ind_dir / "cohort_metadata.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["stratum"] == "healthy_inrange"]
    raw = np.stack([np.loadtxt(ind_dir / "txts" / r["filename"], skiprows=1)[:, 1:] for r in rows])
    ind_data = ds.preprocessor.transform(raw)
    ind_loads = np.array([float(r["load_ohm"]) for r in rows])

    config = json.loads(args.config.read_text())
    flags = {"main_test": [], "independent": []}
    for seed in SEEDS:
        path = args.weights / f"ablation_transformer/physics_ssa_fixed_load/seed_{seed}/checkpoints/best"
        model = ContrastiveAutoencoder.load(str(path), config=config)
        scorer = EmbeddingAnomalyScorer(
            _get_embeddings_batched(model, ds.train_data), method="knn", k=5, normalize=True
        )
        tau = np.percentile(scorer.score(_get_embeddings_batched(model, healthy_val)), 97.5)
        flags["main_test"].append(scorer.score(_get_embeddings_batched(model, ds.test_data[y_test == 0])) > tau)
        flags["independent"].append(scorer.score(_get_embeddings_batched(model, ind_data)) > tau)

    result = {"seeds": list(SEEDS), "threshold": "97.5th percentile of 100 healthy validation scores"}
    for name, load in (("main_test", test_loads), ("independent", ind_loads)):
        decisions = np.array(flags[name], dtype=float)
        result[name] = {
            label: {"n_healthy": int(mask.sum()), "fpr_pct": float(100 * decisions[:, mask].mean()),
                    "fpr_pct_by_seed": [float(100 * row[mask].mean()) for row in decisions]}
            for label, mask in (
                ("2_to_4_ohm", load < 4.0), ("4_to_8_ohm", load >= 4.0), ("all", load > 0)
            )
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {i: (d["n_healthy"], round(d["fpr_pct"], 2)) for i, d in result[k].items()} for k in flags}))


if __name__ == "__main__":
    main()
