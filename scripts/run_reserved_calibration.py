#!/usr/bin/env python3
"""Study 2: how reliable is the alarm, and how does that change with the load?

Two independent parts (design and reading of outcomes: ``docs/MLWA_COMMENT_STUDIES.md``):

- noise: the archived networks and every comparator on the same repeated noise bank;
- calibration: 200 healthy sweeps train, 100 stop the training and 100 only calibrate,
  over several random splits and ten seeds. The new units are only scored at the end.

    uv run python scripts/run_reserved_calibration.py --splits 5 --noise-repeats 30
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import mlwa_comment_studies as S  # noqa: E402

COMPARATORS = ("ssa_residual_uniform", "ssa_residual_healthy_rms", "mahalanobis_lw", "pca_var99",
               "pca_d8_retro", "raw_knn5")
BOOTSTRAP = 10000


def make_comparator(key: str, train_x: np.ndarray, frequencies: np.ndarray, preprocessor: Any) -> Any:
    from src.evaluation.baselines import MahalanobisDetector, PCAReconstructionDetector, RawKNNDetector
    from src.evaluation.physical_residual import SSAManifoldResidualDetector
    from src.evaluation.protocols import select_pca_rank_unsupervised

    if key.startswith("ssa_residual_"):
        det = SSAManifoldResidualDetector(frequencies=frequencies, converter=S.nominal_converter(),
                                          preprocessor=preprocessor, weighting=key[len("ssa_residual_"):])
    elif key == "mahalanobis_lw":
        det = MahalanobisDetector(ridge=None)
    elif key == "pca_var99":
        det = PCAReconstructionDetector(n_components=select_pca_rank_unsupervised(train_x), seed=42)
    elif key == "pca_d8_retro":
        det = PCAReconstructionDetector(n_components=8, seed=42)
    else:
        det = RawKNNDetector(n_neighbors=5)
    return det.fit(train_x)


# -------------------------------------------------------------------------- noise
def noise_one(method: str, seed: int, repeats: int, base: str) -> str:
    """Scores of one method (or archived network) on the clean sweeps and the noise bank."""
    out = Path(base) / "noise" / f"{method}_{seed}.npz"
    if out.exists():
        return f"noise {method} {seed}: already done"
    d = S.load_benchmark()
    std = d["preprocessor"].transform
    raw = {"train": d["raw"][d["train_idx"]], "val": d["raw"][d["val_scoring_idx"]],
           "test": d["raw"][d["test_idx"]], "cohort": d["cohort_raw"]}
    network = method == "transformer"
    if network:
        model = S.load_archived(seed)
        bank = S.knn(S.embed(model, std(raw["train"])))
        score = lambda x, b=bank: b.score(S.embed(model, x))  # noqa: E731
    else:
        score = make_comparator(method, std(raw["train"]), d["frequencies"], d["preprocessor"]).score
    keep = {f"clean/{p}": score(std(raw[p])) for p in ("val", "test", "cohort")}
    for i, level in enumerate(S.NOISE_LEVELS):
        # The new units are only used at the noise level quoted for them in the paper.
        parts = ("val", "test", "cohort") if level == S.MAIN_NOISE else ("val", "test")
        store: Dict[str, List[np.ndarray]] = {}
        for r in range(repeats):
            x = {p: std(S.noisy(raw[p], level, r, p)) for p in parts}
            if network:
                emb = {p: S.embed(model, v) for p, v in x.items()}
                again = S.knn(S.embed(model, std(S.noisy(raw["train"], level, r, "train"))))
                for p, e in emb.items():
                    store.setdefault(f"frozen/{p}", []).append(bank.score(e))
                    store.setdefault(f"recal/{p}", []).append(again.score(e))
            else:
                for p, v in x.items():
                    store.setdefault(f"frozen/{p}", []).append(score(v))
        keep.update({f"{i}/{k}": np.stack(v) for k, v in store.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **keep)
    tmp.replace(out)
    return f"noise {method} {seed}: done"


def groups(d: Dict[str, Any]) -> Dict[str, Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    st = d["cohort_stratum"]
    return {"benchmark": ("test", d["test_y"] == 0, d["test_y"] == 1, S.isolated_modes(d["test_var"])),
            "new_units": ("cohort", st == "healthy_inrange", st == "inband_single", d["cohort_fault"])}


def summarize_noise(d: Dict[str, Any], base: Path, repeats: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Networks are averaged within each realization, so the SD is over realizations."""
    rows: List[Dict[str, Any]] = []
    methods = [("transformer", s) for s in S.SEEDS_10] + [(m, 0) for m in COMPARATORS]
    for method, seed in methods:
        with np.load(base / "noise" / f"{method}_{seed}.npz") as archive:
            z = {k: archive[k] for k in archive.files}
        clean = S.threshold(z["clean/val"])
        for sweeps, (part, healthy, fault, modes) in groups(d).items():
            for i, level in enumerate(S.NOISE_LEVELS):
                if f"{i}/frozen/{part}" not in z:
                    continue
                for r in range(repeats):
                    frozen = z[f"{i}/frozen/{part}"][r]
                    val = z.get(f"{i}/recal/val", z[f"{i}/frozen/val"])[r]
                    recal = z.get(f"{i}/recal/{part}", z[f"{i}/frozen/{part}"])[r]
                    for protocol, scores, tau in (("frozen", frozen, clean),
                                                  ("recalibrated", recal, S.threshold(val))):
                        rows.append({"method": method, "seed": seed, "sweeps": sweeps, "sigma_db": level[0],
                                     "sigma_deg": level[1], "protocol": protocol, "repeat": r,
                                     **S.rates(scores > tau, healthy, fault, modes),
                                     "ap05": S.average_precision(scores, healthy, fault)})
    metrics = ("f1", "false_alarms_pct", "recall", "ap05", *(f"recall_{m}" for m in S.FAULTS))
    cells: Dict[tuple, Dict[int, List[Dict[str, Any]]]] = {}
    for row in rows:
        key = (row["sweeps"], row["protocol"], f"{row['sigma_db']:.2f}", row["method"])
        cells.setdefault(key, {}).setdefault(row["repeat"], []).append(row)
    out: Dict[str, Any] = {}
    for (sweeps, protocol, level, method), by_repeat in cells.items():
        block = {}
        for m in metrics:
            v = np.array([np.mean([x[m] for x in by_repeat[r]]) for r in sorted(by_repeat)])
            block[m] = {"mean": float(v.mean()), "sd_over_realizations": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "min": float(v.min()), "max": float(v.max())}
        out.setdefault(sweeps, {}).setdefault(protocol, {}).setdefault(level, {})[method] = block
    return out, rows


# -------------------------------------------------------------------- calibration
def split_healthy(pool: np.ndarray, split: int) -> Dict[str, np.ndarray]:
    """Random 200/100/100 partition of the 400 healthy sweeps outside the test set."""
    order = np.random.default_rng([35, 2, int(split)]).permutation(np.sort(pool))
    return {"train": order[:200], "stop": order[200:300], "calibration": order[300:400]}


def calibration_one(split: int, seed: int, epochs: int, base: str) -> str:
    """One network (seed >= 0) or all comparators (seed < 0) of one split."""
    folder = Path(base) / "calibration" / f"split_{split}"
    d = S.load_benchmark()
    parts = split_healthy(np.concatenate([d["train_idx"], d["val_idx"]]), split)
    raw = {k: d["raw"][v] for k, v in parts.items()}
    raw.update(test=d["raw"][d["test_idx"]], cohort=d["cohort_raw"])
    pre = S.fit_preprocessor(raw["train"])
    x = {k: pre.transform(v) for k, v in raw.items()}
    names = ["transformer"] if seed >= 0 else [m for m in COMPARATORS if m != "pca_d8_retro"]
    for name in names:
        out = folder / (f"seed_{seed}/scores.npz" if seed >= 0 else f"{name}.npz")
        if out.exists():
            continue
        if seed >= 0:
            model = S.train_network("physical", seed, x["train"], x["stop"], d["frequencies"], pre.scaler,
                                    out.parent, epochs)
            bank = S.knn(S.embed(model, x["train"]))
            score = lambda v, m=model, b=bank: b.score(S.embed(m, v))  # noqa: E731
        else:
            score = make_comparator(name, x["train"], d["frequencies"], pre).score
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: score(x[k]) for k in ("stop", "calibration", "test", "cohort")})
        tmp.replace(out)
    return f"calibration split {split} {'seed ' + str(seed) if seed >= 0 else 'comparators'}: done"


def variance_shares(table: np.ndarray) -> Dict[str, float]:
    """Shares of split, seed and remainder in a (splits x seeds) table (two-way, no replicates)."""
    k, n = table.shape
    total = table.mean()
    ms_split = n * ((table.mean(1) - total) ** 2).sum() / max(k - 1, 1)
    ms_seed = k * ((table.mean(0) - total) ** 2).sum() / max(n - 1, 1)
    rest = table - table.mean(1, keepdims=True) - table.mean(0, keepdims=True) + total
    ms_rest = (rest ** 2).sum() / max((k - 1) * (n - 1), 1)
    parts = np.array([max((ms_split - ms_rest) / n, 0), max((ms_seed - ms_rest) / k, 0), ms_rest])
    share = parts / parts.sum() if parts.sum() > 0 else np.zeros(3)
    return dict(zip(("split", "seed", "remainder"), map(float, share)))


def band_difference(flagged: np.ndarray, load: np.ndarray, seed: int = 35) -> Dict[str, float]:
    """False alarms below minus above 4 ohm; interval resamples sweeps, not networks.

    ``flagged`` holds, for every healthy sweep, the fraction of networks that flag it.
    """
    low, high = flagged[load < 4.0], flagged[load >= 4.0]
    rng = np.random.default_rng(seed)
    boot = (rng.choice(low, (BOOTSTRAP, len(low))).mean(1) - rng.choice(high, (BOOTSTRAP, len(high))).mean(1))
    return {"difference_pct": float(100 * (low.mean() - high.mean())),
            "ci_low_pct": float(100 * np.percentile(boot, 2.5)), "ci_high_pct": float(100 * np.percentile(boot, 97.5)),
            "n_low": int(len(low)), "n_high": int(len(high))}


def summarize_calibration(d: Dict[str, Any], base: Path, splits: int, seeds: List[int]
                          ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    loads = {"benchmark": d["load"][d["test_idx"]], "new_units": d["cohort_load"]}
    rows: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {}
    for method in ("transformer", *(m for m in COMPARATORS if m != "pca_d8_retro")):
        members = [(k, s) for k in range(splits) for s in (seeds if method == "transformer" else [0])]
        files = [base / "calibration" / f"split_{k}" / (f"seed_{s}/scores.npz" if method == "transformer" else f"{method}.npz")
                 for k, s in members]
        scores = []
        for p in files:
            with np.load(p) as z:
                scores.append({k: z[k] for k in z.files})
        tau = {"reserved": np.array([S.threshold(z["calibration"]) for z in scores]),
               "reused": np.array([S.threshold(z["stop"]) for z in scores])}
        shape = (splits, len(members) // splits)
        block: Dict[str, Any] = {"n_detectors": len(members), "threshold": {
            "reserved_mean": float(tau["reserved"].mean()),
            "reserved_cv_pct": float(100 * tau["reserved"].std(ddof=1) / tau["reserved"].mean()),
            "reserved_over_reused_median": float(np.median(tau["reserved"] / tau["reused"])),
            "reserved_max_over_min": float(tau["reserved"].max() / tau["reserved"].min())}}
        if shape[0] > 1 and shape[1] > 1:
            block["threshold"]["variance_shares"] = variance_shares(tau["reserved"].reshape(shape))
        for sweeps, (part, healthy, fault, modes) in groups(d).items():
            load = loads[sweeps]
            g: Dict[str, Any] = {}
            for rule, taus in tau.items():
                pred = np.stack([z[part] > t for z, t in zip(scores, taus)])
                per = [S.rates(p, healthy, fault, modes) for p in pred]
                for (k, s), t, res in zip(members, taus, per):
                    row = {"method": method, "split": k, "seed": s, "sweeps": sweeps, "rule": rule, "threshold": t, **res}
                    rows.append(row)
                    for name, (lo, hi) in {**S.LOAD_BANDS, **S.LOAD_BANDS_FINE}.items():
                        sel = healthy & (load >= lo) & (load < hi)
                        row[f"false_alarms_pct_{name}"] = float(100 * pred[members.index((k, s))][sel].mean())
                fa = np.array([r["false_alarms_pct"] for r in per])
                entry: Dict[str, Any] = {
                    "false_alarms_pct": {"mean": float(fa.mean()), "sd": float(fa.std(ddof=1)) if len(fa) > 1 else 0.0,
                                         "p05": float(np.percentile(fa, 5)), "p95": float(np.percentile(fa, 95)),
                                         "min": float(fa.min()), "max": float(fa.max())},
                    "recall_mean": float(np.mean([r["recall"] for r in per])),
                    "f1_mean": float(np.mean([r["f1"] for r in per])), "by_load": {}}
                share = pred.mean(0)
                for name, (lo, hi) in {**S.LOAD_BANDS, **S.LOAD_BANDS_FINE}.items():
                    sel = (load >= lo) & (load < hi)
                    fpr, rec = share[healthy & sel].mean(), share[fault & sel].mean()
                    entry["by_load"][name] = {"n_healthy": int((healthy & sel).sum()), "n_fault": int((fault & sel).sum()),
                                              "false_alarms_pct": float(100 * fpr), "recall": float(rec),
                                              "ppv_at_5pct": S.ppv(float(rec), float(fpr))}
                entry["low_minus_high_load"] = band_difference(share[healthy], load[healthy])
                by_split = pred.reshape(*shape, -1).mean(1)
                entry["low_minus_high_by_split_pct"] = [
                    float(100 * (p[healthy & (load < 4)].mean() - p[healthy & (load >= 4)].mean())) for p in by_split]
                g[rule] = entry
            g["reserved_minus_reused_false_alarms_pct"] = (
                g["reserved"]["false_alarms_pct"]["mean"] - g["reused"]["false_alarms_pct"]["mean"])
            block[sweeps] = g
        out[method] = block
    return out, rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _logged(function: str, task: tuple) -> None:
    S.log(globals()[function](*task))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--noise-repeats", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs", type=Path, default=S.RUNS / "reserved_calibration")
    ap.add_argument("--results", type=Path, default=S.RESULTS)
    a = ap.parse_args()
    seeds, base = list(S.SEEDS_10[:a.n_seeds]), str(a.runs)
    methods = [("transformer", s) for s in S.SEEDS_10] + [(m, 0) for m in COMPARATORS]
    tasks = [("noise_one", (m, s, a.noise_repeats, base)) for m, s in methods]
    tasks += [("calibration_one", (k, -1, a.epochs, base)) for k in range(a.splits)]
    tasks += [("calibration_one", (k, s, a.epochs, base)) for k in range(a.splits) for s in seeds]
    S.log(f"{len(tasks)} tasks, {a.workers} at a time")
    S.run_tasks(_logged, tasks, a.workers, a.threads)
    d = S.load_benchmark()
    noise, noise_rows = summarize_noise(d, a.runs, a.noise_repeats)
    write_csv(a.results / "repeated_noise.csv", noise_rows)
    S.write_json(a.results / "repeated_noise.json", {"noise_repeats": a.noise_repeats, "summary": noise})
    calib, calib_rows = summarize_calibration(d, a.runs, a.splits, seeds)
    write_csv(a.results / "reserved_calibration.csv", calib_rows)
    prov = {str(p.parent.relative_to(a.runs)): {k: v for k, v in json.loads(p.read_text()).items() if k != "val_loss"}
            for p in sorted(a.runs.glob("calibration/split_*/seed_*/provenance.json"))}
    S.write_json(a.results / "reserved_calibration.json",
                 {"splits": a.splits, "seeds": seeds, "summary": calib, "networks": prov})
    S.log("finished")


if __name__ == "__main__":
    main()
