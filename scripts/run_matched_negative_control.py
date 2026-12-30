#!/usr/bin/env python3
"""Study 1: how much of the gain comes from the shape of the synthetic fault?

Three generators (averaged model, heuristic, size-matched smooth perturbations) are
compared over paired training runs. Design, metrics and reading of every outcome were
committed before training: ``docs/MLWA_COMMENT_STUDIES.md``.

    uv run python scripts/run_matched_negative_control.py --design-check
    uv run python scripts/run_matched_negative_control.py --seeds 200042-200051
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import mlwa_comment_studies as S  # noqa: E402

ARMS = ("physical", "heuristic", "matched")
LENGTH_GRID = (0.15, 0.20, 0.25, 0.30, 0.35, 0.50)


def smoothness(h1: np.ndarray, h0: np.ndarray, x: np.ndarray) -> np.ndarray:
    """RMS slope (per decade) of the log ratio over its RMS value."""
    ratio = h1 / h0
    g = np.log(np.abs(ratio)) + 1j * np.unwrap(np.angle(ratio), axis=-1)
    slope = np.gradient(g, x, axis=-1)
    return np.sqrt((np.abs(slope) ** 2).mean(-1) / (np.abs(g) ** 2).mean(-1))


def design_check(per_sweep: int = 5) -> Dict[str, Any]:
    """Compare both generators on the healthy training sweeps; no network involved."""
    from src.data.matched_perturbation import BAND_EDGES_HZ, LENGTH_SCALE_DECADES, MatchedSmoothInjector

    d = S.load_benchmark()
    f, scaler = d["frequencies"], d["preprocessor"].scaler
    x = d["preprocessor"].transform(d["raw"][d["train_idx"]])
    to_h = lambda a: (lambda b: b[..., 0] + 1j * b[..., 1])(scaler.inverse_transform(a))  # noqa: E731
    anchors = np.repeat(x, per_sweep, axis=0)

    def draw(length: float) -> Dict[str, Any]:
        match = MatchedSmoothInjector(f, scaler, S.nominal_converter(), seed=35, length_scale=length)
        phys = S.make_injector("physical", 35, f, scaler)
        a, b = [], []
        for s in anchors:
            a.append(match.inject(s)[0])
            b.append(phys.inject(s)[0])
        return {"matched": np.array(a), "physical": np.array(b), "injector": match}

    grid = {}
    for length in LENGTH_GRID:
        r = draw(length)
        grid[f"{length:.2f}"] = float(np.median(smoothness(to_h(r["matched"]), to_h(anchors), np.log10(f))))
        if length == LENGTH_SCALE_DECADES:
            chosen = r
    inj, h0 = chosen["injector"], to_h(anchors)
    dm, dp = chosen["matched"] - anchors, chosen["physical"] - anchors
    nm, np_ = (np.linalg.norm(v.reshape(len(v), -1), axis=1) for v in (dm, dp))
    em, ep = (inj.band_energy(to_h(chosen[k]) - h0) for k in ("matched", "physical"))
    cosine = (dm * dp).sum((1, 2)) / (nm * np_)
    q = lambda v: [float(t) for t in np.percentile(v, [5, 25, 50, 75, 95])]  # noqa: E731
    reference = float(np.median(smoothness(to_h(chosen["physical"]), h0, np.log10(f))))
    report = {
        "n_pairs": int(len(anchors)), "band_edges_hz": [e for e in BAND_EDGES_HZ if np.isfinite(e)],
        "norm_quantiles_5_25_50_75_95": {"physical": q(np_), "matched": q(nm)},
        "max_relative_norm_error": float(np.max(np.abs(nm / np_ - 1))),
        "mean_energy_share_by_band": {"physical": (ep / ep.sum(1, keepdims=True)).mean(0).tolist(),
                                      "matched": (em / em.sum(1, keepdims=True)).mean(0).tolist()},
        "max_abs_energy_share_difference": float(np.max(np.abs((em - ep) / ep.sum(1, keepdims=True)))),
        "smoothness_per_decade": {"physical": reference, "matched_by_length_scale": grid},
        "length_scale_decades": LENGTH_SCALE_DECADES,
        "cosine_with_physical_quantiles": q(cosine),
        "share_with_cosine_above_0p9": float(np.mean(cosine > 0.9)),
        "unmatched_draws": inj.stats["unmatched"],
    }
    closest = min(grid, key=lambda k: abs(np.log(grid[k] / reference)))
    report["passed"] = bool(report["max_relative_norm_error"] < 0.01 and report["unmatched_draws"] == 0
                            and report["max_abs_energy_share_difference"] < 0.01
                            and float(closest) == LENGTH_SCALE_DECADES)
    return report


def run_one(arm: str, seed: int, epochs: int, repeats: int, base: str) -> str:
    """Train one network and store its scores on every sweep and noise realization."""
    out = Path(base) / arm / f"seed_{seed}"
    if (out / "scores.npz").exists():
        return f"{arm} {seed}: already done"
    d = S.load_benchmark()
    pre = d["preprocessor"]
    std = lambda raw: pre.transform(raw)  # noqa: E731
    raw_train, raw_val = d["raw"][d["train_idx"]], d["raw"][d["val_scoring_idx"]]
    model = S.train_network(arm, seed, std(raw_train), std(d["raw"][d["val_idx"]]), d["frequencies"],
                            pre.scaler, out, epochs)
    bank = S.knn(S.embed(model, std(raw_train)))
    raw_eval = {"test": d["raw"][d["test_idx"]], "cohort": d["cohort_raw"]}
    keep: Dict[str, Any] = {"val": bank.score(S.embed(model, std(raw_val)))}
    for part, raw in raw_eval.items():
        keep[part] = bank.score(S.embed(model, std(raw)))
    noise: Dict[str, List[np.ndarray]] = {}
    for r in range(repeats):
        level = S.MAIN_NOISE
        again = S.knn(S.embed(model, std(S.noisy(raw_train, level, r, "train"))))
        noise.setdefault("val_recal", []).append(
            again.score(S.embed(model, std(S.noisy(raw_val, level, r, "val")))))
        for part, raw in raw_eval.items():
            e = S.embed(model, std(S.noisy(raw, level, r, part)))
            noise.setdefault(f"{part}_frozen", []).append(bank.score(e))
            noise.setdefault(f"{part}_recal", []).append(again.score(e))
    tmp = out / "scores.tmp.npz"
    np.savez_compressed(tmp, **keep, **{k: np.stack(v) for k, v in noise.items()})
    tmp.replace(out / "scores.npz")
    p = json.loads((out / "provenance.json").read_text())
    return f"{arm} {seed}: {p['epochs_trained']} epochs, {p['training_seconds']:.0f} s"


def collect(seeds: List[int], base: Path) -> List[Dict[str, Any]]:
    d = S.load_benchmark()
    st = d["cohort_stratum"]
    groups = {
        "benchmark": ("test", d["test_y"] == 0, d["test_y"] == 1, S.isolated_modes(d["test_var"])),
        "new_units": ("cohort", st == "healthy_inrange", st == "inband_single", d["cohort_fault"]),
    }
    rows = []
    for arm in ARMS:
        for seed in seeds:
            with np.load(base / arm / f"seed_{seed}" / "scores.npz") as z:
                s = {k: z[k] for k in z.files}
            clean = S.threshold(s["val"])
            for name, (part, healthy, fault, modes) in groups.items():
                cases = [("clean", 0, s[part], clean)]
                for r in range(len(s["val_recal"])):
                    cases.append(("noisy_frozen", r, s[f"{part}_frozen"][r], clean))
                    cases.append(("noisy_recalibrated", r, s[f"{part}_recal"][r], S.threshold(s["val_recal"][r])))
                for condition, r, scores, tau in cases:
                    rows.append({"arm": arm, "seed": seed, "sweeps": name, "condition": condition, "repeat": r,
                                 **S.rates(scores > tau, healthy, fault, modes),
                                 "ap05": S.average_precision(scores, healthy, fault)})
    return rows


def summarize(rows: List[Dict[str, Any]], seeds: List[int]) -> Dict[str, Any]:
    from src.evaluation.fault_analysis import paired_sign_flip_test

    metrics = ("f1", "false_alarms_pct", "recall", "ap05", *(f"recall_{m}" for m in S.FAULTS))
    out: Dict[str, Any] = {}
    for sweeps in ("benchmark", "new_units"):
        for condition in ("clean", "noisy_frozen", "noisy_recalibrated"):
            block: Dict[str, Any] = {"arms": {}, "paired": {}}
            table = {a: {m: np.array([np.mean([r[m] for r in rows if (r["arm"], r["seed"], r["sweeps"], r["condition"])
                                               == (a, s, sweeps, condition)]) for s in seeds]) for m in metrics} for a in ARMS}
            for a in ARMS:
                block["arms"][a] = {m: {"mean": float(v.mean()), "sample_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                        "values": v.tolist()} for m, v in table[a].items()}
            for a, b in (("physical", "matched"), ("matched", "heuristic"), ("physical", "heuristic")):
                block["paired"][f"{a}_minus_{b}"] = {m: paired_sign_flip_test(table[a][m], table[b][m]) for m in metrics}
            out[f"{sweeps}/{condition}"] = block
    return out


def parse_seeds(text: str) -> List[int]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(t) for t in text.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=parse_seeds, default=list(S.SEEDS_10))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--noise-repeats", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs", type=Path, default=S.RUNS / "matched_negatives")
    ap.add_argument("--results", type=Path, default=S.RESULTS)
    ap.add_argument("--design-check", action="store_true", help="only check and store the matching")
    a = ap.parse_args()
    check_file = a.results / "matched_negative_design_check.json"
    if a.design_check:
        report = design_check()
        S.write_json(check_file, report)
        print(json.dumps(report, indent=1))
        sys.exit(0 if report["passed"] else 1)
    if not check_file.exists() or not json.loads(check_file.read_text())["passed"]:
        raise SystemExit("Run --design-check first: the matching must be stored before training")
    tasks = [(arm, seed, a.epochs, a.noise_repeats, str(a.runs)) for seed in a.seeds for arm in ARMS]
    S.log(f"{len(tasks)} networks, {a.workers} at a time")
    S.run_tasks(_logged, [(t,) for t in tasks], a.workers, a.threads)
    rows = collect(a.seeds, a.runs)
    prov = {f"{arm}/{seed}": {k: v for k, v in json.loads(
        (a.runs / arm / f"seed_{seed}" / "provenance.json").read_text()).items() if k != "val_loss"}
        for arm in ARMS for seed in a.seeds}
    for seed in a.seeds:
        if len({prov[f"{arm}/{seed}"]["initial_weights_sha256"] for arm in ARMS}) != 1:
            raise RuntimeError(f"Initial weights differ between arms for seed {seed}")
    a.results.mkdir(parents=True, exist_ok=True)
    with (a.results / "matched_negative_control.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    S.write_json(a.results / "matched_negative_control.json",
                 {"seeds": a.seeds, "noise_repeats": a.noise_repeats, "summary": summarize(rows, a.seeds),
                  "networks": prov})
    S.log("finished")


def _logged(task: tuple) -> None:
    S.log(run_one(*task))


if __name__ == "__main__":
    main()
