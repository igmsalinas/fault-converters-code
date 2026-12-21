#!/usr/bin/env python3
"""Compute matched-pair ratio errors using only the known load.

For each non-control paired healthy/fault sweep pair in the archived
``dataset_03_paired_ratio_audit`` cohort, writes the nominal-load ratio error,
the load-only ratio error (actual anchor load, all other components nominal),
and the known-load / known-unit oracle error to
``papers/results/mlwa_study_dataset02/paired_ratio_load_only.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.physics_anomaly import BuckConverter
from src.evaluation.physical_residual import PARAM_NAMES
from src.evaluation.ratio_audit import (
    compute_paired_load_only_error,
    compute_paired_ratio_discrepancy,
)

RESULTS_DIR = ROOT / "papers" / "results" / "mlwa_study_dataset02"
COHORT_DIR = ROOT / "data" / "buck" / "buck_data_v2" / "dataset_03_paired_ratio_audit"
OUT_CSV = RESULTS_DIR / "paired_ratio_load_only.csv"

FIELDNAMES = [
    "filename",
    "fault_component",
    "load_ohm",
    "unit_tag",
    "severity_tier",
    "nom_ratio_rel_fault_l2",
    "load_only_rel_fault_l2",
    "known_load_rel_fault_l2",
]


def _load_spectrum(cohort_dir: Path, filename: str) -> tuple[np.ndarray, np.ndarray]:
    freq, mag_db, phase_deg = np.loadtxt(cohort_dir / "txts" / filename, skiprows=1).T
    h_complex = 10.0 ** (mag_db / 20.0) * np.exp(1j * np.deg2rad(phase_deg))
    return np.asarray(freq, dtype=np.float64), np.asarray(h_complex, dtype=np.complex128)


def main() -> None:
    with (COHORT_DIR / "cohort_metadata.csv").open("r", encoding="utf-8", newline="") as stream:
        metadata = list(csv.DictReader(stream))
    anchors: Dict[str, Dict[str, str]] = {
        row["pair_group"]: row for row in metadata if row["role"] == "anchor"
    }
    base_converter = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    records: List[Dict[str, object]] = []
    for row in metadata:
        if row["role"] != "paired_fault" or row["severity_tier"] == "boundary_0p70":
            continue
        anchor = anchors[row["pair_group"]]
        frequencies, h_healthy = _load_spectrum(COHORT_DIR, anchor["filename"])
        fault_frequencies, h_fault = _load_spectrum(COHORT_DIR, row["filename"])
        if not np.array_equal(frequencies, fault_frequencies):
            raise ValueError(f"Frequency grid mismatch for {row['filename']}")

        fault_component = row["fault_component"]
        fault_nominal_multiplier = float(row["nominal_relative_multiplier"])
        anchor_multipliers = {name: float(anchor[name]) for name in PARAM_NAMES}

        disc = compute_paired_ratio_discrepancy(
            h_healthy=h_healthy,
            h_fault=h_fault,
            frequencies=frequencies,
            base_converter=base_converter,
            anchor_multipliers=anchor_multipliers,
            fault_component=fault_component,
            fault_nominal_multiplier=fault_nominal_multiplier,
        )
        load_only = compute_paired_load_only_error(
            h_healthy=h_healthy,
            h_fault=h_fault,
            frequencies=frequencies,
            base_converter=base_converter,
            anchor_load_multiplier=float(anchor["Rout"]),
            fault_component=fault_component,
            fault_nominal_multiplier=fault_nominal_multiplier,
        )
        records.append(
            {
                "filename": row["filename"],
                "fault_component": fault_component,
                "load_ohm": float(row["load_ohm"]),
                "unit_tag": row["unit_tag"],
                "severity_tier": row["severity_tier"],
                "nom_ratio_rel_fault_l2": disc["nom_ratio_rel_fault_l2"],
                "load_only_rel_fault_l2": load_only,
                "known_load_rel_fault_l2": disc["known_load_rel_fault_l2"],
            }
        )

    if len(records) != 135:
        raise ValueError(f"Expected 135 main paired faults, found {len(records)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} rows to {OUT_CSV.relative_to(ROOT)}")
    for mode in ("Cout", "Lout", "Esr_C", "Esr_L", "Rds_1"):
        medians = [
            100.0
            * float(
                np.median(
                    [
                        float(r["load_only_rel_fault_l2"])
                        for r in records
                        if r["fault_component"] == mode
                        and abs(float(r["load_ohm"]) - load) < 1e-6
                    ]
                )
            )
            for load in (2.0, 4.0, 8.0)
        ]
        print(f"  {mode}: " + " / ".join(f"{value:.2f}" for value in medians))
    global_median = 100.0 * float(
        np.median([float(r["load_only_rel_fault_l2"]) for r in records])
    )
    print(f"  global median: {global_median:.3f}%")


if __name__ == "__main__":
    main()
