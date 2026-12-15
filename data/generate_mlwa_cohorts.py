#!/usr/bin/env python3
"""Parallel Altair PSIM 2026 generator for MLWA validation cohorts.

Generates two switched-PSIM AC-sweep cohorts under ``data/buck/buck_data_v2/``:
1. ``dataset_03_paired_ratio_audit`` (243 sweeps): exact matched healthy-fault pairs
   sharing identical operating load (2, 4, 8 ohm) and identical non-faulted
   component tolerances.
2. ``dataset_03_independent`` (560 sweeps): fresh LHS healthy sweeps (n=200),
   intermediate guard-band single faults (n=150), fresh in-band single faults
   (n=150), and extended light-load CCM sweeps (8..10 ohm, n=60).

Runs via Windows ``.venv_win`` with ``psimapipy`` (exact same ``buck.psimsch``
and ``parameters.txt`` used for ``dataset_02``), with full real-time manifest
recording and resume support.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_cd = _load_module("src.data.cohort_designer", _REPO_ROOT / "src" / "data" / "cohort_designer.py")
COMPONENTS_SIX = _cd.COMPONENTS_SIX

PSIM_PATH = os.environ.get("PSIM_PATH", r"C:\Altair\Altair_PSIM_2026")

# Worker globals
_p1 = None
_worker_temp_dir = None
_template_path = None


def parse_value(val_str: str) -> float:
    s = val_str.strip()
    mult = 1.0
    if s.endswith("m"):
        mult, s = 1e-3, s[:-1]
    elif s.endswith("u"):
        mult, s = 1e-6, s[:-1]
    elif s.endswith("n"):
        mult, s = 1e-9, s[:-1]
    elif s.endswith(("k", "K")):
        mult, s = 1e3, s[:-1]
    elif s.endswith("M") or s.lower().endswith("meg"):
        mult = 1e6
        s = s[:-3] if s.lower().endswith("meg") else s[:-1]
    return float(s) * mult


def read_nominal_params(param_file: Path) -> Dict[str, float]:
    params: Dict[str, float] = {"Simview": 0}
    try:
        lines = param_file.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = param_file.read_text(encoding="utf-16").splitlines()
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        params[k.strip()] = parse_value(v)
    return params


def init_worker(psim_path: str, template_file: str, temp_root: str) -> None:
    global _p1, _worker_temp_dir, _template_path
    try:
        from psimapipy import PSIM

        _p1 = PSIM(psim_path)
    except Exception as exc:
        print(f"Error initializing PSIM in worker {os.getpid()}: {exc}", flush=True)
        _p1 = None
    _worker_temp_dir = os.path.join(temp_root, f"worker_{os.getpid()}")
    os.makedirs(_worker_temp_dir, exist_ok=True)
    _template_path = os.path.abspath(template_file)


def run_one_simulation(
    task: Tuple[str, Dict[str, float]],
    output_txts_dir: str,
    nominal_params: Dict[str, float],
) -> Optional[str]:
    global _p1, _worker_temp_dir, _template_path
    filename, multipliers = task
    if _p1 is None or _worker_temp_dir is None or _template_path is None:
        return None

    psimsch_path = os.path.join(_worker_temp_dir, "buck.psimsch")
    output_file = os.path.join(_worker_temp_dir, "buck.txt")
    shutil.copy(_template_path, psimsch_path)

    params = dict(nominal_params)
    for comp in COMPONENTS_SIX:
        params[comp] = float(nominal_params[comp]) * float(multipliers[comp])

    try:
        res = _p1.PsimSimulate(psimsch_path, output_file, **params)
        if res.Result == 0:
            print(f"PSIM error on {filename}: {res.ErrorMessage}", flush=True)
            return None
    except Exception as exc:
        print(f"PSIM exception on {filename}: {exc}", flush=True)
        return None

    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        print(f"PSIM produced empty output for {filename}", flush=True)
        return None

    dest = os.path.join(output_txts_dir, filename)
    shutil.copy(output_file, dest)
    return filename


def _write_manifests(
    dataset_dir: Path,
    rows: List[Dict[str, Any]],
    completed: set[str],
    cohort_name: str,
    nominal_params: Dict[str, float],
) -> None:
    done_rows = [r for r in rows if r["filename"] in completed]

    # Standard manifest.csv compatible with src/data/loader.py
    std_fields = ["filename", "set", "label", "n_faults", "mode", "key", *COMPONENTS_SIX]
    with (dataset_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=std_fields)
        w.writeheader()
        for r in done_rows:
            out = {
                "filename": r["filename"],
                "set": r["set"],
                "label": r["label"],
                "n_faults": r["n_faults"],
                "mode": r["mode"],
                "key": r["key"],
            }
            for c in COMPONENTS_SIX:
                out[c] = f"{float(r['multipliers'][c]):.6f}"
            w.writerow(out)

    # Rich cohort_metadata.csv preserving pair_group / stratum / anchor-relative multipliers
    extra_keys = [
        k
        for k in (
            "role",
            "pair_group",
            "unit_tag",
            "stratum",
            "load_ohm",
            "fault_component",
            "severity_tier",
            "nominal_relative_multiplier",
            "anchor_relative_multiplier",
        )
        if done_rows and k in done_rows[0]
    ]
    meta_fields = std_fields + extra_keys
    with (dataset_dir / "cohort_metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=meta_fields)
        w.writeheader()
        for r in done_rows:
            out = {
                "filename": r["filename"],
                "set": r["set"],
                "label": r["label"],
                "n_faults": r["n_faults"],
                "mode": r["mode"],
                "key": r["key"],
            }
            for c in COMPONENTS_SIX:
                out[c] = f"{float(r['multipliers'][c]):.6f}"
            for ek in extra_keys:
                out[ek] = r.get(ek, "")
            w.writerow(out)

    info = {
        "converter": "buck",
        "dataset_name": cohort_name,
        "n_planned": len(rows),
        "n_completed": len(done_rows),
        "components": list(COMPONENTS_SIX),
        "nominal_parameters": nominal_params,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (dataset_dir / "dataset.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def run_cohort(
    cohort_name: str,
    rows: List[Dict[str, Any]],
    output_root: Path,
    template_path: Path,
    nominal_params: Dict[str, float],
    workers: int,
    estimate_only: bool,
) -> None:
    dataset_dir = output_root / cohort_name
    txts_dir = dataset_dir / "txts"
    txts_dir.mkdir(parents=True, exist_ok=True)

    existing = {
        r["filename"]
        for r in rows
        if (txts_dir / r["filename"]).exists() and (txts_dir / r["filename"]).stat().st_size > 0
    }
    pending = [(r["filename"], r["multipliers"]) for r in rows if r["filename"] not in existing]
    print(
        f"[{cohort_name}] planned={len(rows)}, already_done={len(existing)}, "
        f"pending={len(pending)} (est ~{len(pending) * 3.0 / max(1, workers) / 60.0:.1f} min @ {workers}w)",
        flush=True,
    )
    if estimate_only:
        return

    if not pending:
        _write_manifests(dataset_dir, rows, existing, cohort_name, nominal_params)
        print(f"[{cohort_name}] All files present; manifests refreshed.", flush=True)
        return

    temp_root = os.path.join(
        tempfile.gettempdir(), f"psim_mlwa_{cohort_name}_{os.getpid()}"
    )
    os.makedirs(temp_root, exist_ok=True)
    completed = set(existing)
    t0 = time.time()
    worker_fn = partial(
        run_one_simulation,
        output_txts_dir=str(txts_dir),
        nominal_params=nominal_params,
    )
    try:
        with Pool(
            processes=max(1, workers),
            initializer=init_worker,
            initargs=(PSIM_PATH, str(template_path), temp_root),
        ) as pool:
            for idx, fname in enumerate(pool.imap_unordered(worker_fn, pending), start=1):
                if fname is not None:
                    completed.add(fname)
                if idx % 25 == 0 or idx == len(pending):
                    _write_manifests(dataset_dir, rows, completed, cohort_name, nominal_params)
                    elapsed = time.time() - t0
                    rate = idx / max(elapsed, 1e-6)
                    rem = (len(pending) - idx) / max(rate, 1e-6)
                    print(
                        f"  [{cohort_name}] {idx}/{len(pending)} processed "
                        f"(ok={len(completed)}/{len(rows)}) | {elapsed:.1f}s elapsed, ~{rem:.0f}s left",
                        flush=True,
                    )
    finally:
        _write_manifests(dataset_dir, rows, completed, cohort_name, nominal_params)
        shutil.rmtree(temp_root, ignore_errors=True)

    print(
        f"[{cohort_name}] Finished: {len(completed)}/{len(rows)} completed in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MLWA PSIM 2026 validation cohorts")
    parser.add_argument(
        "--cohort",
        choices=("all", "paired", "independent"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()

    buck_dir = _REPO_ROOT / "data" / "buck"
    template_path = buck_dir / "buck.psimsch"
    nominal_params = read_nominal_params(buck_dir / "parameters.txt")
    output_root = buck_dir / "buck_data_v2"

    if args.cohort in ("all", "paired"):
        paired_rows = _cd.build_paired_ratio_audit_cohort(
            loads_ohm=(2.0, 4.0, 8.0),
            n_random_anchors_per_load=2,
            seed=301,
        )
        run_cohort(
            "dataset_03_paired_ratio_audit",
            paired_rows,
            output_root,
            template_path,
            nominal_params,
            args.workers,
            args.estimate,
        )

    if args.cohort in ("all", "independent"):
        ind_rows = _cd.build_independent_validation_cohort(
            n_healthy=100,
            n_intermediate_per_mode=15,
            n_inband_per_mode=15,
            n_extrap_healthy=15,
            n_extrap_fault_per_mode=3,
            seed=401,
        )
        run_cohort(
            "dataset_03_independent",
            ind_rows,
            output_root,
            template_path,
            nominal_params,
            args.workers,
            args.estimate,
        )


if __name__ == "__main__":
    main()
