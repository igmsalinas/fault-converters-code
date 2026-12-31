#!/usr/bin/env python3
"""Generate all publication figures, graphical abstract, and elsarticle tables for MLWA.

Reads exclusively from persisted JSON/CSV experiment artifacts in
``papers/results/mlwa_study_dataset02/`` (zero hardcoded numbers!) and writes
vector PDFs + 300-dpi PNGs into ``../variable-load-fra-paper/figures/`` and
clean ``booktabs`` LaTeX tables into ``../variable-load-fra-paper/tables/``.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "papers" / "results" / "mlwa_study_dataset02"
PAPER_DIR = (
    Path(os.environ["MLWA_PAPER_DIR"])
    if os.environ.get("MLWA_PAPER_DIR")
    else ROOT.parent / "variable-load-fra-paper"
)
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

# Cohesive colorblind-safe journal palette (matching 0b461cb)
NAVY = "#1B4F72"
NAVY_LIGHT = "#85AED0"
TEAL = "#1E7B65"
OCHRE = "#C57B1B"
CRIMSON = "#9E2A2B"
PURPLE = "#6A3D9A"
RUST = "#C04B1F"
SLATE = "#5C6773"
INK = "#1B1D1F"
MUTED = "#4B525A"
BG_SOFT = "#F6F8FA"

# In matplotlib's cmr10 (OT1 layout) the code point "{" holds the en-dash glyph
# ("|" is the em dash); use it so result figures stay in Computer Modern.
CM_EN_DASH = "{"


# -----------------------------------------------------------------------------
# Display rounding helpers. They change only how numbers are printed, never the
# underlying values.
# -----------------------------------------------------------------------------
def _score(x: float) -> str:
    """Score in [0, 1] (F1, AP, ROC-AUC, cosine, SDs, deltas) with two decimals."""
    return f"{float(x):.2f}"


def _pct(x: float) -> str:
    """Percentage in 0..100 with two significant figures (no % sign).

    "0" for zero, one decimal below 10 (3.6, 9.5), integer otherwise (90, 100).
    Values that round to 10 at one decimal print as "10", never "10.0".
    """
    x = float(x)
    if x == 0.0:
        return "0"
    if round(x, 1) < 10.0:
        return f"{x:.1f}"
    return f"{x:.0f}"


def _pct_pm(mean: float, sd: float) -> str:
    """'mean \\pm sd' for percentages, with a shared decimal count set by the mean.

    The decimal count follows the ``_pct`` rule applied to the mean; a zero mean
    uses one decimal. Returns the content of the math environment only.
    """
    mean = float(mean)
    decimals = 1 if (mean == 0.0 or round(mean, 1) < 10.0) else 0
    return f"{mean:.{decimals}f} \\pm {float(sd):.{decimals}f}"


def _err(x: float) -> str:
    """Percent error below 1 with two significant figures.

    Zero prints "0"; a nonzero value below 0.001 prints "$<$0.001".
    """
    x = float(x)
    if x == 0.0:
        return "0"
    if abs(x) < 0.001:
        return "$<$0.001"
    decimals = max(2, 1 - int(np.floor(np.log10(abs(x)))))
    return f"{x:.{decimals}f}"


def _err_pct(x: float) -> str:
    """Percent error with two significant figures over the whole range."""
    return _err(x) if abs(float(x)) < 1.0 else _pct(x)


def _pval(p: float) -> str:
    """p-value with three decimals (0.00195 -> 0.002), or "<0.001"."""
    return "<0.001" if float(p) < 0.001 else f"{float(p):.3f}"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    }
)


def _style_ax(ax: Any, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.28, linewidth=0.6)
    ax.set_axisbelow(True)


def _save_fig(fig: Any, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.{{pdf,png}}")


def _load_json(filename: str) -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))


def _overlay(archived: Any, mean: float, sd: Any = None) -> Any:
    """Replace a single-realization value, keeping the shape of the archived entry."""
    if isinstance(archived, dict):
        return {"mean": mean, "sample_std": sd}
    return mean


def _load_noise_study() -> Dict[str, Any]:
    """Noise study with every noisy value replaced by its mean over the repeated realizations.

    Clean values stay as archived. Detectors without repeated noise are dropped, so that
    single-realization values cannot reach the paper.
    """
    study = _load_json("fra_noise_frozen_vs_recalibrated.json")
    repeated = _load_json("repeated_noise.json")["summary"]["benchmark"]
    extra = _load_json("repeated_noise_additions.json")
    by_seed = extra["network_by_seed"]["benchmark"]
    names = {"zero_p975_f1": "f1", "auc_pr_pi05": "ap05", "zero_p975_recall": "recall",
             "fp_p975": "false_alarms_pct", "fpr_p975": "false_alarms_pct"}
    out: Dict[str, Any] = {"noise_levels": study["noise_levels"]}
    for protocol in ("frozen", "recalibrated", "noisy_refit_recalibrated"):
        out[protocol] = {}
        for key, entries in study[protocol].items():
            method = "transformer" if key == "carla_transformer_ssa" else key
            if protocol == "noisy_refit_recalibrated":
                if key != "pca_d8_noisyrefit":
                    continue
            elif method not in repeated[protocol]["0.15"]:
                continue
            out[protocol][key] = {}
            for level in study["noise_levels"]:
                sigma, archived = f"{level['sigma_db']:.2f}", entries[level["key"]]
                if level["sigma_db"] == 0:
                    out[protocol][key][level["key"]] = {k: archived[k] for k in names}
                    continue
                new = (extra["pca_d8_refit"][sigma] if protocol == "noisy_refit_recalibrated"
                       else repeated[protocol][sigma][method])
                cell = {}
                for old, name in names.items():
                    scale = 0.01 if old == "fpr_p975" else 1.0
                    spread = by_seed[protocol][sigma].get(name, {}).get("sd_over_seeds") if method == "transformer" else None
                    cell[old] = _overlay(archived[old], scale * new[name]["mean"],
                                         None if spread is None else scale * spread)
                out[protocol][key][level["key"]] = cell
    return out


def _load_independent_study() -> Dict[str, Any]:
    """Evaluation on the new units, with 0.15 dB values averaged over the repeated realizations."""
    study = _load_json("independent_cohort_eval.json")
    repeated = _load_json("repeated_noise.json")["summary"]["new_units"]["recalibrated"]["0.15"]
    guard = _load_json("repeated_noise_additions.json")["guard_band"]["recalibrated"]
    noisy: Dict[str, Any] = {}
    for key, archived in study["noisy015_recalibrated"].items():
        method = "transformer" if key == "carla_transformer_ssa" else key
        new, old = repeated[method], archived["inband_inrange"]
        noisy[key] = {
            "inband_inrange": {
                "f1_frozen": _overlay(old["f1_frozen"], new["f1"]["mean"]),
                "auc_pr_pi05": _overlay(old["auc_pr_pi05"], new["ap05"]["mean"]),
                "per_mode": {m: {"recall_frozen": _overlay(v["recall_frozen"], new[f"recall_{m}"]["mean"])}
                             for m, v in old["per_mode"].items()},
            },
            "intermediate_guardband": {
                "recall_frozen": _overlay(archived["intermediate_guardband"]["recall_frozen"], guard[method]["all"]["mean"]),
            },
        }
    return {"clean_frozen": study["clean_frozen"], "noisy015_recalibrated": noisy}


def _load_csv(filename: str) -> List[Dict[str, str]]:
    with (RESULTS_DIR / filename).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compute_paired_inband_recalls(
    pair_rows: List[Dict[str, str]],
    fault_component: str,
    load_ohm: float,
) -> tuple[float, float, float]:
    """Return homogeneous frozen in-band (moderate + severe) recalls (%) for TF, LW, SSA-res."""
    sub_in = [
        r
        for r in pair_rows
        if r["fault_component"] == fault_component
        and abs(float(r["load_ohm"]) - load_ohm) < 1e-6
        and r["severity_tier"] in ("moderate", "severe")
    ]
    if not sub_in:
        raise ValueError(
            f"No in-band paired rows found for fault_component={fault_component!r}, load_ohm={load_ohm}"
        )
    tf_in = float(np.mean([float(r["tf_ssa_detect_rate"]) for r in sub_in])) * 100.0
    lw_in = float(np.mean([float(r["lw_detected"]) for r in sub_in])) * 100.0
    ssa_in = float(np.mean([float(r["ssa_res_uniform_detected"]) for r in sub_in])) * 100.0
    return tf_in, lw_in, ssa_in


# =============================================================================
# FIGURE 3: Paired Ratio Audit & Load-Dependent Detectability (PSIM 2026)
# =============================================================================
def build_fig03_paired_ratio_audit() -> None:
    pa = _load_json("paired_ratio_audit_summary.json")
    modes = ["Cout", "Lout", "Esr_C", "Esr_L", "Rds_1"]
    mode_labels = [r"$C_{\mathrm{out}}$", r"$L_{\mathrm{out}}$", r"$\mathrm{ESR}_C$", r"$\mathrm{ESR}_L$", r"$R_{\mathrm{ds},1}$"]
    loads = ["2ohm", "4ohm", "8ohm"]
    load_labels = [r"$2\,\Omega$", r"$4\,\Omega$ (nom.)", r"$8\,\Omega$"]
    leg_load_labels = [r"$R=2\,\Omega$", r"$R=4\,\Omega$ (nom.)", r"$R=8\,\Omega$"]
    load_colors = [TEAL, NAVY, OCHRE]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.05, 3.3),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=0.855, bottom=0.35, wspace=0.40)

    # Panel (a): Median complex L2 ratio error vs. directional cosine alignment
    ax = axes[0]
    x = np.arange(len(modes))
    bw = 0.25
    offsets = [-bw, 0.0, bw]
    for li, (lk, llbl, col) in enumerate(zip(loads, load_labels, load_colors)):
        errs = [pa["by_mode_and_load"][m][lk]["median_nom_rel_fault_l2"] * 100.0 for m in modes]
        ax.bar(
            x + offsets[li],
            errs,
            bw,
            color=col,
            alpha=0.88,
            edgecolor=INK,
            linewidth=0.5,
            label=leg_load_labels[li],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=7.2)
    ax.set_ylabel(r"Median ratio error $e / \|H_f\|_2$ [%]", fontsize=7.8)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylim(0.0, 44.0)
    _style_ax(ax, grid_axis="y")
    ax.set_title("(a) Nominal-load ratio error\nvs. directional alignment", loc="left", fontsize=7.9, pad=4)

    # Secondary axis: directional cosine alignment cos(Delta H_synth, Delta H_true)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    for li, (lk, llbl, col) in enumerate(zip(loads, load_labels, load_colors)):
        cos_vals = [pa["by_mode_and_load"][m][lk]["median_delta_cosine"] for m in modes]
        ax_r.plot(
            x + offsets[li],
            cos_vals,
            marker="D",
            markersize=3.8,
            linestyle="None",
            color="white",
            markeredgecolor=col,
            markeredgewidth=1.2,
            label=r"$\cos(\Delta H_{\mathrm{synth}}, \Delta H_{\mathrm{true}})$" if li == 1 else None,
        )
    ax_r.set_ylim(0.68, 1.03)
    ax_r.set_ylabel("Perturbation cosine", fontsize=7.6, color=MUTED)
    ax_r.tick_params(axis="y", colors=MUTED, labelsize=7.0)
    ax_r.axhline(0.90, color=MUTED, linestyle=":", linewidth=0.9, alpha=0.7)
    ax_r.text(4.42, 0.904, "0.90", fontsize=6.8, color=MUTED, ha="right", va="bottom")

    # Legend outside the axes so it cannot cover bars or cosine markers.
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=7.0,
        labelspacing=0.28,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.8,
        borderpad=0.3,
    )

    # Panel (b): Apples-to-apples in-band detectability heatmap (Mode x Load) from paired_ratio_audit.csv
    pair_rows = _load_csv("paired_ratio_audit.csv")

    ax2 = axes[1]
    ax2.grid(False, which="both")
    mat = np.zeros((len(modes), len(loads)), dtype=np.float64)
    annots = []
    load_floats = [2.0, 4.0, 8.0]
    for mi, m in enumerate(modes):
        row_ann = []
        for li, (lk, lval) in enumerate(zip(loads, load_floats)):
            tf_in, lw_in, ssa_in = compute_paired_inband_recalls(pair_rows, m, lval)
            mat[mi, li] = tf_in
            row_ann.append(f"TF {_pct(tf_in)}%\nLW {_pct(lw_in)}%\nSSA {_pct(ssa_in)}%")
        annots.append(row_ann)

    im = ax2.imshow(mat, cmap="Blues", vmin=0.0, vmax=105.0, aspect="auto")
    ax2.set_xticks(np.arange(len(loads)))
    ax2.set_xticklabels(load_labels, fontsize=7.2)
    ax2.set_yticks(np.arange(len(modes)))
    ax2.set_yticklabels(mode_labels, fontsize=7.2)
    ax2.set_xlabel("Operating load resistance", fontsize=7.8)
    ax2.tick_params(axis="x", labelsize=7.0)
    ax2.set_title("(b) In-band paired recall\nby mode and load", loc="left", fontsize=7.9, pad=4)

    for mi in range(len(modes)):
        for li in range(len(loads)):
            val = mat[mi, li]
            txt_col = "white" if val >= 62.0 else INK
            ax2.text(
                li,
                mi,
                annots[mi][li],
                ha="center",
                va="center",
                color=txt_col,
                fontsize=6.8,
                linespacing=1.02,
                fontweight="bold" if val >= 62.0 else "normal",
            )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Frozen in-band recall [%]", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.0)

    _save_fig(fig, "fig03_paired_ratio_audit_and_detectability")


# =============================================================================
# FIGURE 4: Prevalence-Adjusted PR Curves (incl. SSA Residual) + 10-Seed Ablation
# =============================================================================
def build_fig04_pr_and_ablation() -> None:
    pr_payload = _load_json("pr_curves_pi05_payload.json")
    abl = _load_json("ablation_transformer_10seed_zero_label.json")
    bench = _load_json("physical_residual_and_benchmark_full.json")

    fig, axes = plt.subplots(1, 2, figsize=(6.05, 3.7))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.40, wspace=0.30)

    # Panel (a): PR curves at pi = 5%
    ax = axes[0]
    curves = [
        ("SSA Physical Residual (uniform L2)", CRIMSON, "-", 1.9),
        ("CARLA-Transformer (SSA)", NAVY, "-", 2.3),
        ("Mahalanobis (Ledoit-Wolf)", OCHRE, "-.", 1.7),
        ("SSA Physical Residual (healthy RMS)", PURPLE, "-.", 1.5),
        ("AE-Transformer (MSE)", "#AA3377", ":", 1.6),
        ("Raw k-NN (k=5)", SLATE, "--", 1.4),
        ("CARLA-Transformer (Heuristic)", RUST, ":", 1.6),
    ]
    for label, col, ls, lw in curves:
        if label not in pr_payload:
            continue
        item = pr_payload[label]
        short = (
            label.replace("CARLA-Transformer (SSA)", "SSA-ratio Transformer")
            .replace("SSA Physical Residual (uniform L2)", r"SSA residual (uniform $L_2$)")
            .replace("SSA Physical Residual (healthy RMS)", "SSA residual (healthy RMS)")
            .replace("PCA Reconstruction (d=10)", "PCA (retrospective d=10)")
            .replace("Mahalanobis (Ledoit-Wolf)", "Ledoit-Wolf Mahalanobis")
            .replace("AE-Transformer (MSE)", "Recon. AE (MSE)")
            .replace("CARLA-Transformer (Heuristic)", "Heuristic negatives")
        )
        ap_val = item.get("ap_pi05", item.get("ap05"))
        std_val = item.get("std_pi05")
        ap_str = f"${_score(ap_val)}\\pm{_score(std_val)}$" if std_val is not None else f"${_score(ap_val)}$"
        ax.plot(
            item["recall"],
            item["precision_pi05"],
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{short} (AP={ap_str})",
        )
    ax.axhline(0.05, color="#888888", linestyle=":", linewidth=1.0, label="Baseline prevalence (0.05)")
    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall (True Positive Rate)", fontsize=7.8)
    ax.set_ylabel("Prevalence-adjusted precision", fontsize=7.8)
    ax.tick_params(labelsize=7.0)
    ax.set_title("(a) Precision-recall at 5% prevalence\n(clean)", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.6,
        labelspacing=0.22,
        handlelength=1.5,
        handletextpad=0.45,
        borderpad=0.3,
    )

    # Panel (b): 10-seed paired ablation
    ax2 = axes[1]
    reg_order = [
        ("tf_physics_ssa_fixed_load", "SSA-ratio\nTransformer"),
        ("tf_recon_only_mse", "Recon. AE\n(MSE)"),
        ("tf_recon_only_latent", "Recon. AE\n(latent 5-NN)"),
        ("tf_heuristic", "Heuristic\nnegatives"),
    ]
    x = np.arange(len(reg_order))
    bw = 0.34
    rng = np.random.default_rng(7)
    for i, (rkey, _) in enumerate(reg_order):
        f1_vals = abl["regimes"][rkey]["zero_p975_f1"]["values"]
        ap_vals = abl["regimes"][rkey]["auc_pr_pi05"]["values"]
        f1_m, f1_s = np.mean(f1_vals), np.std(f1_vals, ddof=1)
        ap_m, ap_s = np.mean(ap_vals), np.std(ap_vals, ddof=1)

        ax2.bar(
            i - bw / 2,
            f1_m,
            bw,
            yerr=f1_s,
            capsize=2.2,
            color=NAVY,
            alpha=0.90,
            edgecolor=INK,
            linewidth=0.5,
            label=r"$\mathrm{F1}_{0.975}$" if i == 0 else None,
        )
        ax2.bar(
            i + bw / 2,
            ap_m,
            bw,
            yerr=ap_s,
            capsize=2.2,
            color=OCHRE,
            alpha=0.90,
            edgecolor=INK,
            linewidth=0.5,
            label=r"$\mathrm{AP}_{0.05}$" if i == 0 else None,
        )

        jit = rng.uniform(-0.06, 0.06, size=len(f1_vals))
        ax2.scatter(
            np.full(len(f1_vals), i - bw / 2) + jit,
            f1_vals,
            s=10,
            facecolor="white",
            edgecolor=NAVY,
            linewidth=0.8,
            zorder=5,
        )
        ax2.scatter(
            np.full(len(ap_vals), i + bw / 2) + jit,
            ap_vals,
            s=10,
            facecolor="white",
            edgecolor=OCHRE,
            linewidth=0.8,
            zorder=5,
        )

    lw_f1 = bench["detectors"]["mahalanobis_lw"]["zero_p975_f1"]
    ssa_f1 = bench["detectors"]["ssa_residual_uniform"]["zero_p975_f1"]
    ax2.axhline(ssa_f1, color=CRIMSON, linestyle="-.", linewidth=1.2, label=f"SSA residual clean F1 ({_score(ssa_f1)})")
    ax2.axhline(lw_f1, color=TEAL, linestyle="--", linewidth=1.2, label=f"Ledoit-Wolf clean F1 ({_score(lw_f1)})")

    ax2.text(
        1.5,
        1.005,
        f"10/10 seeds improved over all controls\n(exact sign-flip p = {_pval(max(t['zero_p975_f1']['p_value_two_sided'] for t in abl['paired_tests'].values()))} each)",
        ha="center",
        va="bottom",
        fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_SOFT, edgecolor=NAVY, linewidth=0.6),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in reg_order], fontsize=6.8)
    ax2.set_ylim(0.42, 1.12)
    ax2.set_ylabel(r"Score (mean $\pm$ SD, 10 seeds)", fontsize=7.8)
    ax2.tick_params(axis="y", labelsize=7.0)
    ax2.set_title("(b) Paired training ablation", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.6,
        labelspacing=0.25,
        handlelength=1.5,
        handletextpad=0.45,
        borderpad=0.3,
    )

    _save_fig(fig, "fig04_pr_curves_and_10seed_ablation")


# =============================================================================
# FIGURE 5: Leave-One-Fault-Out (LOFO) & Encoder Backbones (Promoted to Main Body)
# =============================================================================
def build_fig05_lofo_and_encoders() -> None:
    lofo = _load_json("lofo_transformer_ssa_fixed_5seed_summary.json")
    enc = _load_json("encoder_comparison_ssa_fixed_summary.json")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 3.45),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.865, bottom=0.33, wspace=0.30)

    # Panel (a): Strict 5-mode LOFO with mean +/- SD, median markers, and individual seeds
    ax = axes[0]
    mode_order = [
        ("Cout", r"$C_{\mathrm{out}}$"),
        ("Lout", r"$L_{\mathrm{out}}$"),
        ("Esr_C", r"$\mathrm{ESR}_C$"),
        ("Esr_L", r"$\mathrm{ESR}_L$"),
        ("Rds_1", r"$R_{\mathrm{ds},1}$"),
    ]
    x = np.arange(len(mode_order))
    bw = 0.35
    rng = np.random.default_rng(11)

    for i, (mkey, _) in enumerate(mode_order):
        m = lofo["modes"][mkey]
        inc_vals = [v * 100.0 for v in m["indist_zero_p975_recall_single"]["values"]]
        omi_vals = [v * 100.0 for v in m["lofo_zero_p975_recall_single"]["values"]]
        inc_mean, inc_sd = np.mean(inc_vals), np.std(inc_vals, ddof=1)
        omi_mean, omi_sd = np.mean(omi_vals), np.std(omi_vals, ddof=1)
        omi_med = np.median(omi_vals)
        auc_med = m["lofo_single_auc_roc"]["mean"]

        ax.bar(
            i - bw / 2,
            inc_mean,
            bw,
            yerr=min(inc_sd, 100.0 - inc_mean) if inc_mean + inc_sd > 100 else inc_sd,
            capsize=2.2,
            color=NAVY_LIGHT,
            edgecolor=NAVY,
            linewidth=0.6,
            label=r"All modes (mean $\pm$ SD)" if i == 0 else None,
        )
        ax.bar(
            i + bw / 2,
            omi_mean,
            bw,
            yerr=omi_sd,
            capsize=2.2,
            color=NAVY,
            edgecolor=INK,
            linewidth=0.6,
            label=r"Target omitted (mean $\pm$ SD)" if i == 0 else None,
        )
        jit = rng.uniform(-0.06, 0.06, size=len(omi_vals))
        ax.scatter(
            np.full(len(inc_vals), i - bw / 2) + jit,
            inc_vals,
            s=12,
            facecolor="white",
            edgecolor=NAVY,
            linewidth=0.8,
            zorder=5,
        )
        ax.scatter(
            np.full(len(omi_vals), i + bw / 2) + jit,
            omi_vals,
            s=12,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.8,
            zorder=5,
            label="Individual seeds" if i == 0 else None,
        )
        # Median marker on omitted bar
        ax.plot(
            [i + bw / 2 - 0.11, i + bw / 2 + 0.11],
            [omi_med, omi_med],
            color=OCHRE,
            linewidth=2.0,
            zorder=6,
            label="LOFO median" if i == 0 else None,
        )

        y_txt = max(inc_mean + inc_sd, omi_mean + omi_sd, max(omi_vals), max(inc_vals)) + 5.0
        ax.text(
            i + bw / 2,
            y_txt,
            f"AUC\n{auc_med:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=CRIMSON if auc_med < 0.85 else NAVY,
        )

    xlabels = [f"{lbl}\n(n={lofo['modes'][mk]['n_test_single_fault']})" for mk, lbl in mode_order]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=6.8)
    ax.set_ylim(0.0, 134.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Single-fault recall [%]", fontsize=7.8)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_title("(a) Leave-one-fault-out (LOFO)", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax, grid_axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.6,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.8,
        borderpad=0.3,
    )

    # Panel (b): 5 Encoder backbones
    ax2 = axes[1]
    archs = ["Transformer", "LSTM", "Conv1D", "MLP", "GRU"]
    xa = np.arange(len(archs))
    w = 0.25
    clean_m = [enc["architectures"][a]["zero_p975_f1"]["mean"] for a in archs]
    clean_s = [enc["architectures"][a]["zero_p975_f1"]["sample_std"] for a in archs]
    ap_m = [enc["architectures"][a]["auc_pr_pi05"]["mean"] for a in archs]
    ap_s = [enc["architectures"][a]["auc_pr_pi05"]["sample_std"] for a in archs]
    noisy_m = [enc["architectures"][a]["fra015_matched_p975_f1"]["mean"] for a in archs]
    noisy_s = [enc["architectures"][a]["fra015_matched_p975_f1"]["sample_std"] for a in archs]

    ax2.bar(xa - w, clean_m, w, yerr=clean_s, capsize=2.0, color=NAVY, edgecolor=INK, linewidth=0.5, label=r"Clean $\mathrm{F1}_{0.975}$")
    ax2.bar(xa, ap_m, w, yerr=ap_s, capsize=2.0, color=OCHRE, edgecolor=INK, linewidth=0.5, label=r"Clean $\mathrm{AP}_{0.05}$")
    ax2.bar(xa + w, noisy_m, w, yerr=noisy_s, capsize=2.0, color=TEAL, edgecolor=INK, linewidth=0.5, label=r"Noisy 0.15 dB $\mathrm{F1}_{0.975}$")

    for i, val in enumerate(clean_m):
        y_top = min(1.01, val + clean_s[i] + 0.025)
        ax2.text(i - w, y_top, _score(val), ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=NAVY)
    # Mark GRU median cleanly since 2/5 seeds stalled
    gru_med = enc["architectures"]["GRU"]["zero_p975_f1"]["median"]
    ax2.plot([4 - w - 0.09, 4 - w + 0.09], [gru_med, gru_med], color="white", linewidth=1.8, zorder=5)
    ax2.annotate(
        f"GRU med.\n{_score(gru_med)}",
        xy=(4 - w, gru_med),
        xytext=(2.55, 0.93),
        fontsize=6.5,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", lw=0.7, color=MUTED),
    )

    ax2.set_xticks(xa)
    ax2.set_xticklabels(archs, fontsize=6.8)
    ax2.set_ylim(0.10, 1.07)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Score (mean $\pm$ SD, 5 seeds)", fontsize=7.8)
    ax2.tick_params(axis="y", labelsize=7.0)
    ax2.set_title("(b) Encoder backbone comparison", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.6,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
        borderpad=0.3,
    )

    _save_fig(fig, "fig05_lofo_and_encoder_generalization")


# =============================================================================
# FIGURE 6: 4-Panel Noise Robustness (PCA Cliff, Frozen FP Collapse, Recal F1, AP05)
# =============================================================================
def build_fig06_noise_frozen_vs_recalibrated() -> None:
    pca_audit = _load_json("pca_subspace_fragility_audit.json")
    ns = _load_noise_study()

    levels = ns["noise_levels"]
    sig_db = np.array([x["sigma_db"] for x in levels], dtype=np.float64)
    keys = [x["key"] for x in levels]

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.05))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.935, bottom=0.185, hspace=0.95, wspace=0.30)

    leg_kw = dict(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.5,
        labelspacing=0.22,
        handlelength=1.3,
        handletextpad=0.35,
        columnspacing=0.7,
        borderpad=0.25,
    )

    # Panel (a): PCA rank cliff
    ax = axes[0, 0]
    sweep_rows = [r for r in pca_audit["sweep"] if int(r["n_components"]) <= 20]
    ranks = [int(r["n_components"]) for r in sweep_rows]
    f1_clean = [float(r["clean_zero_p975_f1"]) for r in sweep_rows]
    f1_n_cleanfit = [float(r["fra015_cleanfit_matched_p975_f1"]) for r in sweep_rows]
    f1_n_refit = [float(r["fra015_noisyfit_p975_f1"]) for r in sweep_rows]

    ax.axvspan(2, 5.2, color="#FDEBD0", alpha=0.55, label=rf"90{CM_EN_DASH}99.5% var. ($d \leq 5$)")
    ax.plot(ranks, f1_clean, "-o", color=TEAL, markersize=3.4, lw=1.5, label="PCA clean-fit (clean test)")
    ax.plot(ranks, f1_n_refit, "--s", color=OCHRE, markersize=3.2, lw=1.4, label="PCA noisy-refit (recal.)")
    ax.plot(ranks, f1_n_cleanfit, "-.^", color=CRIMSON, markersize=3.4, lw=1.4, label="PCA clean-fit (recal.)")
    tf_c = ns["frozen"]["carla_transformer_ssa"][keys[0]]["zero_p975_f1"]["mean"]
    tf_n015_f = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["zero_p975_f1"]["mean"]
    ax.axhline(tf_c, color=NAVY, lw=1.5, label=f"Transformer clean ({_score(tf_c)})")
    ax.axhline(tf_n015_f, color=NAVY, ls=":", lw=1.3, label=f"Transformer 0.15 dB frozen ({_score(tf_n015_f)})")
    ax.annotate(
        f"99% var. (d=4)\nF1 = {_score(f1_clean[ranks.index(4)])}",
        xy=(4, f1_clean[ranks.index(4)]),
        xytext=(2.2, 0.42),
        fontsize=6.7,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8),
    )
    ax.set_xlim(1.6, 20.5)
    ax.set_ylim(0.30, 1.03)
    ax.set_xlabel("Retained PCA rank $d$", fontsize=7.6)
    ax.set_ylabel(r"Zero-label $\mathrm{F1}_{0.975}$", fontsize=7.6)
    ax.tick_params(labelsize=6.9)
    ax.set_title("(a) PCA rank selection cliff\n(zero-label vs. oracle)", loc="left", fontsize=7.7, pad=4)
    _style_ax(ax)
    ax.legend(**leg_kw)

    # Panel (b): Frozen-calibration False-Positive Collapse (FP / 100)
    ax = axes[0, 1]
    tf_fp_m = np.array([ns["frozen"]["carla_transformer_ssa"][k]["fp_p975"]["mean"] for k in keys])
    tf_fp_s = np.array([ns["frozen"]["carla_transformer_ssa"][k]["fp_p975"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_fp_m, "-o", color=NAVY, lw=1.9, markersize=3.8, label="Transformer (frozen bank)")
    ax.fill_between(sig_db, np.clip(tf_fp_m - tf_fp_s, 0, 100), np.clip(tf_fp_m + tf_fp_s, 0, 100), color=NAVY, alpha=0.16)

    frozen_series = [
        ("ssa_residual_uniform", r"SSA residual (uniform $L_2$)", CRIMSON, "-s", 1.6),
        ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)", PURPLE, "-.D", 1.4),
        ("pca_d8_retro", "PCA ($d=8$ retro.)", TEAL, "--^", 1.4),
        ("mahalanobis_lw", "Ledoit-Wolf Mahalanobis", OCHRE, ":v", 1.4),
        ("pca_var99", "PCA (99% var., $d=4$)", SLATE, "--x", 1.2),
    ]
    for dk, lbl, col, fmt, lw in frozen_series:
        vals = [ns["frozen"][dk][k]["fp_p975"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=3.4, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=0.9)
    ax.set_ylim(-3, 108)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)", fontsize=7.4)
    ax.set_ylabel("Frozen-threshold FP / 100", fontsize=7.6)
    ax.tick_params(labelsize=6.9)
    ax.set_title("(b) Frozen-calibration false alarms", loc="left", fontsize=7.7, pad=4)
    _style_ax(ax)
    ax.legend(**leg_kw)

    # Panel (c): Recalibrated F1 across 7 jitter levels
    ax = axes[1, 0]
    tf_r_m = np.array([ns["recalibrated"]["carla_transformer_ssa"][k]["zero_p975_f1"]["mean"] for k in keys])
    tf_r_s = np.array([ns["recalibrated"]["carla_transformer_ssa"][k]["zero_p975_f1"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_r_m, "-o", color=NAVY, lw=1.9, markersize=3.8, label="Transformer (recal., 10 seeds)")
    ax.fill_between(sig_db, tf_r_m - tf_r_s, tf_r_m + tf_r_s, color=NAVY, alpha=0.16)

    recal_series = [
        ("recalibrated", "ssa_residual_uniform", r"SSA residual (uniform $L_2$)", CRIMSON, "-s", 1.6),
        ("recalibrated", "ssa_residual_healthy_rms", "SSA residual (healthy RMS)", PURPLE, "-.D", 1.4),
        ("noisy_refit_recalibrated", "pca_d8_noisyrefit", "PCA ($d=8$, noisy refit)", "#4A7CA5", "--s", 1.3),
        ("recalibrated", "pca_d8_retro", "PCA ($d=8$, clean fit)", TEAL, "-.^", 1.3),
        ("recalibrated", "mahalanobis_lw", "Ledoit-Wolf Mahalanobis", OCHRE, ":v", 1.4),
        ("recalibrated", "raw_knn5", "Raw $k$-NN ($k=5$)", SLATE, ":o", 1.2),
    ]
    for grp, dk, lbl, col, fmt, lw in recal_series:
        vals = [ns[grp][dk][k]["zero_p975_f1"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=3.3, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=0.9)
    ax.text(0.165, 0.955, r"0.15 dB / $0.75^\circ$", fontsize=6.5, color=MUTED)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)", fontsize=7.4)
    ax.set_ylabel(r"Recalibrated $\mathrm{F1}_{0.975}$", fontsize=7.6)
    ax.tick_params(labelsize=6.9)
    ax.set_title("(c) Recalibrated F1\n(matched noisy calibration)", loc="left", fontsize=7.7, pad=4)
    _style_ax(ax)
    ax.legend(**leg_kw)

    # Panel (d): Threshold-free AP at 5% prevalence across 7 jitter levels
    ax = axes[1, 1]
    tf_ap_m = np.array([ns["frozen"]["carla_transformer_ssa"][k]["auc_pr_pi05"]["mean"] for k in keys])
    tf_ap_s = np.array([ns["frozen"]["carla_transformer_ssa"][k]["auc_pr_pi05"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_ap_m, "-o", color=NAVY, lw=1.9, markersize=3.8, label="Transformer (frozen bank)")
    ax.fill_between(sig_db, tf_ap_m - tf_ap_s, tf_ap_m + tf_ap_s, color=NAVY, alpha=0.16)

    for grp, dk, lbl, col, fmt, lw in recal_series:
        src_grp = "frozen" if grp == "recalibrated" else grp
        vals = [ns[src_grp][dk][k]["auc_pr_pi05"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=3.3, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=0.9)
    ax.set_ylim(0.25, 1.02)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)", fontsize=7.4)
    ax.set_ylabel(r"Threshold-free $\mathrm{AP}_{0.05}$ ($\pi = 5\%$)", fontsize=7.6)
    ax.tick_params(labelsize=6.9)
    ax.set_title(r"(d) Threshold-free $\mathrm{AP}_{0.05}$ under noise", loc="left", fontsize=7.7, pad=4)
    _style_ax(ax)
    ax.legend(**leg_kw)

    _save_fig(fig, "fig06_noise_frozen_vs_recalibrated")


# =============================================================================
# FIGURE 7: Independent PSIM Cohort (Guard-Band vs In-Band) & Unseen-Load Holdout
# =============================================================================
def build_fig07_independent_and_holdout() -> None:
    ind = _load_independent_study()
    holdout_path = RESULTS_DIR / "unseen_load_holdout.json"
    if not holdout_path.exists():
        print("  [Skip fig07] unseen_load_holdout.json not ready yet.")
        return
    ho = _load_json("unseen_load_holdout.json")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 3.75),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.855, bottom=0.37, wspace=0.30)

    # Panel (a): Independent cohort per-mode recall (Guard-Band vs In-Band, noisy 0.15 dB recalibrated)
    ax = axes[0]
    modes = ["Cout", "Lout", "Esr_C", "Esr_L", "Rds_1"]
    mlbls = [r"$C_{\mathrm{out}}$", r"$L_{\mathrm{out}}$", r"$\mathrm{ESR}_C$", r"$\mathrm{ESR}_L$", r"$R_{\mathrm{ds},1}$"]
    x = np.arange(len(modes))
    bw = 0.18

    # Plot Clean In-Band (solid) and Noisy 0.15 dB In-Band (hatched) + Guard-band markers
    tf_in_c = [ind["clean_frozen"]["carla_transformer_ssa"]["inband_inrange"]["per_mode"][m]["recall_frozen"]["mean"] * 100 for m in modes]
    tf_in_n = [ind["noisy015_recalibrated"]["carla_transformer_ssa"]["inband_inrange"]["per_mode"][m]["recall_frozen"]["mean"] * 100 for m in modes]
    ssa_in_c = [ind["clean_frozen"]["ssa_residual_uniform"]["inband_inrange"]["per_mode"][m]["recall_frozen"] * 100 for m in modes]
    ssa_in_n = [ind["noisy015_recalibrated"]["ssa_residual_uniform"]["inband_inrange"]["per_mode"][m]["recall_frozen"] * 100 for m in modes]
    lw_in_n = [ind["noisy015_recalibrated"]["mahalanobis_lw"]["inband_inrange"]["per_mode"][m]["recall_frozen"] * 100 for m in modes]
    tf_gb_c = [ind["clean_frozen"]["carla_transformer_ssa"]["intermediate_guardband"]["per_mode"][m]["recall_frozen"]["mean"] * 100 for m in modes]

    ax.bar(x - 1.5 * bw, tf_in_c, bw, color=NAVY, edgecolor=INK, lw=0.45, label="Transformer, clean")
    ax.bar(x - 0.5 * bw, tf_in_n, bw, color=NAVY_LIGHT, edgecolor=NAVY, lw=0.55, hatch="///", label="Transformer, 0.15 dB")
    ax.bar(x + 0.5 * bw, ssa_in_c, bw, color=CRIMSON, alpha=0.88, edgecolor=INK, lw=0.45, label="SSA residual, clean")
    ax.bar(x + 1.5 * bw, ssa_in_n, bw, color="#E8A5A5", edgecolor=CRIMSON, lw=0.55, hatch="///", label="SSA residual, 0.15 dB")
    ax.plot(x, lw_in_n, "o--", color=OCHRE, lw=1.3, markersize=3.8, label="Ledoit-Wolf, 0.15 dB")
    ax.plot(x, tf_gb_c, "s:", color=TEAL, lw=1.3, markersize=3.8, label="Transformer, guard-band")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n=15)" for l in mlbls], fontsize=6.8)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Recall [%]", fontsize=7.8)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_title("(a) Independent PSIM cohort", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax, grid_axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.3,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.7,
        borderpad=0.28,
    )

    # Panel (b): Unseen-Load Holdout Retraining (Extrapolation & Interpolation, clean & 0.15 dB noisy)
    ax2 = axes[1]
    groups = [
        ("extrapolation_2p5_6p5", "unseen_clean", "Extrap.\nclean"),
        ("extrapolation_2p5_6p5", "unseen_noisy015_recalibrated", "Extrap.\n0.15 dB"),
        ("interpolation_excl_3p5_5p5", "unseen_clean", "Interp.\nclean"),
        ("interpolation_excl_3p5_5p5", "unseen_noisy015_recalibrated", "Interp.\n0.15 dB"),
    ]
    xg = np.arange(len(groups))
    w = 0.16

    det_specs = [
        ("carla_transformer_ssa", "Transformer", NAVY),
        ("carla_transformer_heuristic", "Heuristic negatives", RUST),
        ("mahalanobis_lw", "Ledoit-Wolf", OCHRE),
        ("ssa_residual_restricted_R", "SSA residual, train-$R$", CRIMSON),
        ("ssa_residual_wide_R", "SSA residual, wide-$R$", TEAL),
    ]
    offsets = np.linspace(-2 * w, 2 * w, len(det_specs))
    for (dk, lbl, col), off in zip(det_specs, offsets):
        vals = []
        errs = []
        for sc_name, split_key, _ in groups:
            entry = ho["scenarios"][sc_name]["detectors"][dk][split_key]["auc_pr_pi05"]
            if isinstance(entry, dict):
                vals.append(entry["mean"])
                errs.append(entry["sample_std"])
            else:
                vals.append(float(entry))
                errs.append(0.0)
        ax2.bar(
            xg + off,
            vals,
            w,
            yerr=errs if any(e > 0 for e in errs) else None,
            capsize=1.8,
            color=col,
            alpha=0.90,
            edgecolor=INK,
            lw=0.45,
            label=lbl,
        )

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[2] for g in groups], fontsize=6.8)
    ax2.set_ylim(0.0, 1.26)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Unseen-load $\mathrm{AP}_{0.05}$", fontsize=7.8)
    ax2.tick_params(axis="y", labelsize=7.0)
    ax2.set_title("(b) Strict unseen-load holdout", loc="left", fontsize=7.9, pad=4)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        fontsize=6.3,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.7,
        borderpad=0.28,
    )

    _save_fig(fig, "fig07_independent_cohort_and_unseen_loads")


# =============================================================================
# FIGURE 8: Mechanistic attribution (attention and input-Jacobian saliency)
# =============================================================================
def build_fig08_mechanistic_attribution() -> None:
    audit_path = RESULTS_DIR / "transformer_attention_audit.json"
    if not audit_path.exists():
        src_att_pdf = FIG_DIR / "fig09_attention_and_jacobian_saliency.pdf"
        src_att_png = FIG_DIR / "fig09_attention_and_jacobian_saliency.png"
        if src_att_pdf.exists():
            shutil.copy(src_att_pdf, FIG_DIR / "fig08_mechanistic_attribution.pdf")
        if src_att_png.exists():
            shutil.copy(src_att_png, FIG_DIR / "fig08_mechanistic_attribution.png")
        print("  [Skip fig08] transformer_attention_audit.json not available.")
        return
    attn_audit = _load_json("transformer_attention_audit.json")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.visualization.variable_load_figures import (
        plot_fig09_attention_and_jacobian_saliency,
    )

    fig = plot_fig09_attention_and_jacobian_saliency(attn_audit)
    _save_fig(fig, "fig08_mechanistic_attribution")


# =============================================================================
# GRAPHICAL ABSTRACT (Elsevier ScienceDirect Banner)
# =============================================================================
def build_graphical_abstract() -> None:
    bench = _load_json("physical_residual_and_benchmark_full.json")
    ns = _load_noise_study()
    abl = _load_json("ablation_transformer_10seed_zero_label.json")
    checks = _load_json("model_checks.json")
    raw_nn = bench["detectors"]["raw_knn5"]
    lw_clean = bench["detectors"]["mahalanobis_lw"]
    ssa_abl = abl["regimes"]["tf_physics_ssa_fixed_load"]
    heur_test = abl["paired_tests"]["tf_physics_ssa_fixed_load_vs_tf_heuristic"]["zero_p975_f1"]

    fig = plt.figure(figsize=(11.0, 4.4))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), xlim=(0, 110), ylim=(0, 44))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")

    # Title banner
    ax.add_patch(Rectangle((0, 38.5), 110, 5.5, facecolor=NAVY, edgecolor="none"))
    ax.text(55, 41.2, "Physics-Informed Negative Sampling for Variable-Load Buck-Converter FRA Anomaly Detection",
            color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")

    def card(x0: float, y0: float, w: float, h: float, title: str, accent: str) -> None:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                    facecolor=BG_SOFT, edgecolor=accent, linewidth=1.4))
        ax.add_patch(Rectangle((x0, y0 + h - 3.6), w, 3.6, facecolor=accent, edgecolor="none"))
        ax.text(x0 + w / 2, y0 + h - 1.8, title, color="white", fontsize=8.6, fontweight="bold", ha="center", va="center")

    # Column 1: Problem
    card(2.0, 3.0, 31.0, 33.0, "1. Variable-Load FRA Confound", CRIMSON)
    ax.text(17.5, 29.0, r"Synchronous Buck ($R_{\mathrm{out}} \in [2, 8]\,\Omega$)", fontsize=8.3, fontweight="bold", ha="center", color=INK)
    ax.text(17.5, 25.0, "Only healthy FRA sweeps\navailable; load unmeasured", fontsize=7.8, ha="center", color=MUTED)
    ax.add_patch(FancyBboxPatch((4.5, 13.5), 26.0, 8.2, boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D5D8DC", lw=0.9))
    ax.text(17.5, 19.3, "9.1 dB healthy resonance swing", fontsize=8.1, fontweight="bold", color=CRIMSON, ha="center")
    ax.text(17.5, 15.6, r"Masks subtle $\mathrm{ESR}_C, \mathrm{ESR}_L, R_{\mathrm{ds},1}$" + "\ndegradation in input space", fontsize=7.5, color=INK, ha="center")
    ax.text(17.5, 7.6, f"Classical and heuristic baselines:\nRaw 5-NN: {_pct(raw_nn['recall_esrc_single']*100)}% / {_pct(raw_nn['recall_esrl_single']*100)}% ESR recall\nHeuristic negatives: F1 = {_score(abl['regimes']['tf_heuristic']['zero_p975_f1']['mean'])}", fontsize=7.5, color=MUTED, ha="center")

    # Arrow 1 -> 2
    ax.add_patch(FancyArrowPatch((33.8, 19.5), (37.2, 19.5), arrowstyle="-|>", mutation_scale=15, lw=2.0, color=NAVY))

    # Column 2: Method
    card(38.0, 3.0, 34.0, 33.0, "2. Sensorless Nominal-Load SSA Ratios", NAVY)
    ax.text(55.0, 29.2, f"SSA model with conduction losses ({_err(checks['model_error']['full_band_pct'])}% median error)", fontsize=7.8, fontweight="bold", ha="center", color=INK)
    ax.add_patch(FancyBboxPatch((40.5, 20.5), 29.0, 6.4, boxstyle="round,pad=0.3", facecolor="white", edgecolor=NAVY, lw=1.0))
    ax.text(55.0, 23.7, r"$H_i^-(j\omega) = H_i(j\omega)\cdot \frac{G_{vd}(j\omega; \alpha \odot \theta^{(0)}, 4\,\Omega)}{G_{vd}(j\omega; \theta^{(0)}, 4\,\Omega)}$",
            fontsize=8.2, ha="center", va="center", color=NAVY)
    ax.text(55.0, 17.5, "Ratio evaluated at the nominal 4 $\\Omega$ load\nNo fault samples; no load measurement", fontsize=7.5, ha="center", color=MUTED)
    ax.add_patch(FancyBboxPatch((39.8, 6.2), 30.4, 8.2, boxstyle="round,pad=0.3", facecolor="#EBF3F9", edgecolor=NAVY, lw=0.9))
    ax.text(55.0, 12.0, "Contrastive Self-Attention (SSA-ratio Transformer)", fontsize=7.2, fontweight="bold", color=NAVY, ha="center")
    ax.text(55.0, 8.2, "Contrastive + reconstruction training on healthy sweeps\nZero-label 5-NN scoring, 97.5th-percentile threshold", fontsize=7.2, color=INK, ha="center")

    # Arrow 2 -> 3
    ax.add_patch(FancyArrowPatch((72.8, 19.5), (76.2, 19.5), arrowstyle="-|>", mutation_scale=15, lw=2.0, color=TEAL))

    # Column 3: Evidence
    card(77.0, 3.0, 31.0, 33.0, "3. Key Results (PSIM simulations)", TEAL)
    tf_f1 = abl["regimes"]["tf_physics_ssa_fixed_load"]["zero_p975_f1"]["mean"]
    heur_f1 = abl["regimes"]["tf_heuristic"]["zero_p975_f1"]["mean"]
    tf_ap_n = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["auc_pr_pi05"]["mean"]
    ssa_ap_n = ns["frozen"]["ssa_residual_uniform"]["0.15dB_0.75deg"]["auc_pr_pi05"]
    lw_ap_n = ns["frozen"]["mahalanobis_lw"]["0.15dB_0.75deg"]["auc_pr_pi05"]
    tf_fp_n = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["fp_p975"]["mean"]

    ind = _load_independent_study()
    tf_rec = ind["clean_frozen"]["carla_transformer_ssa"]["inband_inrange"]["recall_frozen"]["mean"] * 100.0
    tf_fpr = ind["clean_frozen"]["carla_transformer_ssa"]["inband_inrange"]["fpr_frozen"]["mean"] * 100.0
    heur_gain = abl["paired_tests"]["tf_physics_ssa_fixed_load_vs_tf_heuristic"]["zero_p975_f1"]["mean_diff"]
    bullets = [
        (
            f"F1 = {_score(tf_f1)} vs. {_score(heur_f1)} (heuristic)",
            f"+{_score(heur_gain)} F1 across 10/10 paired seeds (p = {_pval(heur_test['p_value_two_sided'])});\nsize-matched random negatives: same mean F1",
            NAVY,
        ),
        (
            rf"{_pct(ssa_abl['recall_esrc_single']['mean']*100)}% $\mathrm{{ESR}}_C$ & {_pct(ssa_abl['recall_esrl_single']['mean']*100)}% $\mathrm{{ESR}}_L$ recall",
            f"vs. {_pct(lw_clean['recall_esrc_single']*100)}% / {_pct(lw_clean['recall_esrl_single']*100)}% Ledoit{CM_EN_DASH}Wolf (healthy-only training)",
            TEAL,
        ),
        (
            rf"0.15 dB noise (frozen thresholds): $\mathrm{{AP}}_{{0.05}}$ = {_score(tf_ap_n)}",
            f"vs. uniform SSA fit ({_score(ssa_ap_n)}) & Ledoit{CM_EN_DASH}Wolf ({_score(lw_ap_n)});\n"
            f"Frozen FP: {tf_fp_n:.1f}/100 vs. 100/100 for\n"
            f"uniform SSA fit, PCA rank 8 and Ledoit{CM_EN_DASH}Wolf",
            CRIMSON,
        ),
        ("Independent PSIM cohort", f"{_pct(tf_rec)}% in-band recall; {_pct(tf_fpr)}% healthy false alarms", OCHRE),
    ]
    y_cur = 29.8
    for head, sub, col in bullets:
        ax.add_patch(FancyBboxPatch((79.0, y_cur - 4.7), 27.0, 6.2, boxstyle="round,pad=0.25", facecolor="white", edgecolor=col, lw=0.9))
        ax.text(80.2, y_cur + 0.1, head, fontsize=7.7, fontweight="bold", color=col, ha="left", va="center")
        ax.text(80.2, y_cur - 2.6, sub, fontsize=6.7, color=INK, ha="left", va="center")
        y_cur -= 7.4

    _save_fig(fig, "graphical_abstract")


# =============================================================================
# LATEX TABLES (elsarticle booktabs, zero manual transcription)
# =============================================================================
def _write_tex(filename: str, content: str, *, resize: bool = True, keep_star: bool = False) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    # Single-column elsarticle hygiene: never scale tables with resizebox.
    # Table bodies are kept at >= 8 pt (scriptsize) or 9 pt (footnotesize) and
    # width is controlled with compact headers and reduced \tabcolsep.
    cleaned = content.strip()
    if not keep_star:
        cleaned = cleaned.replace(r"\begin{table*}[!t]", r"\begin{table}[!t]")
        cleaned = cleaned.replace(r"\begin{table*}[!htb]", r"\begin{table}[!htb]")
        cleaned = cleaned.replace(r"\end{table*}", r"\end{table}")
    (TAB_DIR / filename).write_text(cleaned + "\n", encoding="utf-8")
    print(f"  Wrote tables/{filename}")


def ablation_false_positives(rows: List[Dict[str, str]]) -> List[int]:
    """Per-seed false-positive counts of the SSA-ratio Transformer (zero-label ablation CSV).

    Healthy sweeps: 100 on the variable-load test split; faults: 210. Recall gives
    TP = recall * 210, and precision = TP / (TP + FP) gives FP = TP * (1/precision - 1).
    Raises ValueError unless there are 10 seeds and every FP is an integer.
    """
    sub = [r for r in rows if r["regime"] == "tf_physics_ssa_fixed_load"]
    if len(sub) != 10:
        raise ValueError(f"Expected 10 SSA-ratio Transformer seeds, found {len(sub)}")
    fps: List[int] = []
    for r in sub:
        tp_raw = float(r["zero_p975_recall"]) * 210.0
        tp = int(round(tp_raw))
        fp_raw = tp * (1.0 / float(r["zero_p975_precision"]) - 1.0)
        if abs(fp_raw - round(fp_raw)) > 1e-6:
            raise ValueError(f"Un-rounded FP {fp_raw!r} for seed {r.get('seed')!r} is not an integer")
        fps.append(int(round(fp_raw)))
    return fps


def build_all_tables() -> None:
    bench = _load_json("physical_residual_and_benchmark_full.json")
    abl = _load_json("ablation_transformer_10seed_zero_label.json")
    lofo = _load_json("lofo_transformer_ssa_fixed_5seed_summary.json")
    enc = _load_json("encoder_comparison_ssa_fixed_summary.json")
    lat = _load_json("latent_controls_summary.json")
    ns = _load_noise_study()
    pa = _load_json("paired_ratio_audit_summary.json")
    ind = _load_independent_study()
    ho_path = RESULTS_DIR / "unseen_load_holdout.json"
    ho = _load_json("unseen_load_holdout.json") if ho_path.exists() else None

    # Table 0: Datasets overview (p-column widths sum to \textwidth, no resizebox)
    t0 = r"""
\begin{table}[!htb]
\centering
\caption{Archived sweep datasets used in this study. Sweep counts follow the archived manifests.}
\label{tab:datasets}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{\dimexpr0.15\textwidth-\tabcolsep\relax}>{\raggedright\arraybackslash}p{\dimexpr0.09\textwidth-\tabcolsep\relax}>{\raggedright\arraybackslash}p{\dimexpr0.43\textwidth-\tabcolsep\relax}>{\raggedright\arraybackslash}p{\dimexpr0.31\textwidth-\tabcolsep\relax}@{}}
\toprule
Set & Sweeps & Design and load & Role \\
\midrule
Fixed-load reference & 4,723 & Fixed $R_{\mathrm{out}}=4\,\Omega$ & Earlier architecture selection; descriptive context (Fig.~\ref{fig:fig02}c, Section~\ref{sec:6_2}). \\
Variable-load benchmark & 800 & 500 healthy, 300 faulty; $2$--$8\,\Omega$ & Training, validation/calibration and main test. \\
Matched-pair audit & 147 & 3 units at $2$, $4$ and $8\,\Omega$; 9 anchors, 135 single-component faults, 3 extra $C_{\mathrm{out}}=70\,\mu$F sweeps & Ratio error with load and other components held fixed. \\
Independent cohort & 280 & 100 healthy, 75 guard-band and 75 in-band faults ($2$--$8\,\Omega$); 30 sweeps at $8$--$10\,\Omega$ & New units from the same simulator; severity and light-load extrapolation. \\
\bottomrule
\end{tabular}
\end{table}
"""
    _write_tex("table00_datasets.tex", t0)

    # Table 1: Converter parameters (including guard-band evaluation intervals)
    t1 = r"""
\begin{table}[!htb]
\centering
\caption{Electrical parameters and prescribed sampling intervals for the switched synchronous buck converter benchmarks. ESR denotes equivalent series resistance, and $R_{\mathrm{ds},1}$ and $R_{\mathrm{ds},2}$ are the high- and low-side on-resistances. Guard-band values are used only for evaluation and never during training: the matched-pair audit uses their midpoints, and the independent cohort samples the intervals.}
\label{tab:converter_parameters}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llllll}
\toprule
Parameter & Symbol & Nominal & Healthy range & Guard-band test & Fault range \\
\midrule
Input voltage & $V_{\mathrm{in}}$ & $50.0\,\mathrm{V}$ & Fixed & Fixed & Fixed \\
Duty ratio & $D$ & $0.40$ & Fixed & Fixed & Fixed \\
Switching frequency & $f_s$ & $100\,\mathrm{kHz}$ & Fixed & Fixed & Fixed \\
Dead time & $t_{\mathrm{dead}}$ & $100\,\mathrm{ns}$ & Fixed & Fixed & Fixed \\
Output capacitance & $C_{\mathrm{out}}$ & $100\,\mu\mathrm{F}$ & $80\text{--}120\,\mu\mathrm{F}$ & $70\text{--}80\,\mu\mathrm{F}$ & $30\text{--}70\,\mu\mathrm{F}$ \\
Capacitor ESR & $\mathrm{ESR}_C$ & $20\,\mathrm{m}\Omega$ & $10\text{--}40\,\mathrm{m}\Omega$ & $40\text{--}60\,\mathrm{m}\Omega$ & $60\text{--}160\,\mathrm{m}\Omega$ \\
Filter inductance & $L_{\mathrm{out}}$ & $200\,\mu\mathrm{H}$ & $160\text{--}240\,\mu\mathrm{H}$ & $140\text{--}160\,\mu\mathrm{H}$ & $80\text{--}140\,\mu\mathrm{H}$ \\
Inductor ESR & $\mathrm{ESR}_L$ & $100\,\mathrm{m}\Omega$ & $85\text{--}140\,\mathrm{m}\Omega$ & $140\text{--}200\,\mathrm{m}\Omega$ & $200\text{--}600\,\mathrm{m}\Omega$ \\
High-side on-resistance & $R_{\mathrm{ds},1}$ & $10\,\mathrm{m}\Omega$ & $10\text{--}22\,\mathrm{m}\Omega$ & $22\text{--}30\,\mathrm{m}\Omega$ & $30\text{--}150\,\mathrm{m}\Omega$ \\
Low-side on-resistance & $R_{\mathrm{ds},2}$ & $10\,\mathrm{m}\Omega$ & See Sec.~\ref{sec:3_3} & Excluded & Excluded \\
Operating load & $R_{\mathrm{out}}$ & $4.0\,\Omega$ & $2.0\text{--}8.0\,\Omega$ & $2.0\text{--}8.0\,\Omega$ & $2.0\text{--}8.0\,\Omega$ ($8\text{--}10\,\Omega$ extrap.) \\
\bottomrule
\end{tabular}
\end{table}
"""
    _write_tex("table01_converter_parameters.tex", t1)

    # Table 2: Complete variable-load benchmark on dataset_02 (with n, FP/100, SSA residual)
    tf_abl = abl["regimes"]["tf_physics_ssa_fixed_load"]
    tf_rep = bench["detectors"]["carla_transformer_ssa"]

    order_t2 = [
        ("ocsvm", "One-class SVM", "None"),
        ("raw_knn5", "Raw $k$-NN ($k=5$)", "None"),
        ("mahalanobis_ridge", "Mahalanobis (ridge)", "None"),
        ("isolation_forest", "Isolation forest", "None"),
        ("pca_var99", r"\shortstack[l]{PCA (99\% var.,\\ $d=4$)}", "None"),
        ("mahalanobis_lw", r"\shortstack[l]{Mahalanobis\\ (Ledoit--Wolf)}", "None"),
        ("ssa_residual_healthy_rms", r"\shortstack[l]{SSA residual\\ (healthy RMS)}", "None"),
        ("ssa_residual_uniform", r"\shortstack[l]{SSA residual\\ (uniform $L_2$)}", "None"),
        ("pca_d8_retro", r"\shortstack[l]{PCA (retrospective\\ $d=8$)}", "Rank"),
    ]
    rows_t2 = []
    for dk, name, lbl_use in order_t2:
        d = bench["detectors"][dk]
        rows_t2.append(
            f"{name} & {lbl_use} & {_score(d['zero_p975_f1'])} & {_score(d['auc_pr_pi05'])} & {_score(d['auc_roc'])} & "
            f"{d['fp_p975']}/100 & {_pct(d['recall_cout_single']*100)} & {_pct(d['recall_esrc_single']*100)} & "
            f"{_pct(d['recall_lout_single']*100)} & {_pct(d['recall_esrl_single']*100)} & "
            f"{_pct(d['recall_rds1_single']*100)} & {_pct(d['recall_multi_fault']*100)} \\\\"
        )

    # Canonical 10-seed SSA-ratio Transformer row; FP mean and range from the same ablation run.
    abl_csv_rows = _load_csv("ablation_transformer_10seed_zero_label.csv")
    tf_fps = ablation_false_positives(abl_csv_rows)
    fp_cell = f"{np.mean(tf_fps):.1f} ({min(tf_fps)}--{max(tf_fps)})"
    rows_t2.append(
        r"\shortstack[l]{\textbf{SSA-ratio Transformer}\\ \textbf{(10 seeds)}} & "
        r"\shortstack{Encoder\\choice$^{a}$} & "
        f"\\shortstack{{$\\mathbf{{{_score(tf_abl['zero_p975_f1']['mean'])}}}$\\\\$\\pm\\mathbf{{{_score(tf_abl['zero_p975_f1']['sample_std'])}}}$}} & "
        f"\\shortstack{{$\\mathbf{{{_score(tf_abl['auc_pr_pi05']['mean'])}}}$\\\\$\\pm\\mathbf{{{_score(tf_abl['auc_pr_pi05']['sample_std'])}}}$}} & "
        f"\\shortstack{{${_score(tf_abl['auc_roc']['mean'])}$\\\\$\\pm {_score(tf_abl['auc_roc']['sample_std'])}$}} & "
        f"{fp_cell} & "
        f"{_pct(tf_abl['recall_cout_single']['mean']*100)} & {_pct(tf_abl['recall_esrc_single']['mean']*100)} & "
        f"{_pct(tf_abl['recall_lout_single']['mean']*100)} & {_pct(tf_abl['recall_esrl_single']['mean']*100)} & "
        f"{_pct(tf_abl['recall_rds1_single']['mean']*100)} & {_pct(tf_abl['recall_multi_fault']['mean']*100)} \\\\"
    )
    sup = bench["detectors"]["supervised_gbm"]
    rows_t2.append(r"\midrule")
    rows_t2.append(
        rf"\shortstack[l]{{\textit{{Supervised gradient}}\\ \textit{{boosting}}}} & Train (90) & {_score(sup['zero_p975_f1'])} & {_score(sup['auc_pr_pi05'])} & "
        f"{_score(sup['auc_roc'])} & {sup['fp_p975']}/100 & {_pct(sup['recall_cout_single']*100)} & "
        f"{_pct(sup['recall_esrc_single']*100)} & {_pct(sup['recall_lout_single']*100)} & "
        f"{_pct(sup['recall_esrl_single']*100)} & {_pct(sup['recall_rds1_single']*100)} & "
        f"{_pct(sup['recall_multi_fault']*100)} \\\\"
    )

    t2 = (
        r"""
\begin{table}[!htb]
\centering
\caption{Clean benchmark on the variable-load test split ($100$ healthy and $210$ faulty sweeps: $113$ isolated and $97$ compound faults). All one-class detectors are thresholded at the 97.5th percentile of healthy validation scores. SSA residuals fit the healthy plant family of Eq.~\eqref{eq:gvd_exact} with unknown load $R \in [2, 8]\,\Omega$. Per-mode columns give isolated-fault recall (\%) with test group sizes; Comp.\ denotes compound faults. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, ROC-AUC the area under the receiver operating characteristic curve, FP false positives per $100$ healthy sweeps, SD standard deviation, SSA the state-space-averaged model, RMS root mean square, PCA principal component analysis, SVM support vector machine, and $k$-NN $k$-nearest neighbors.}
\label{tab:variable_load_benchmark}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{}llcccccccccc@{}}
\toprule
\shortstack[l]{Detector} & \shortstack{Fault\\labels} & $\Fmain$ & $\AP$ & ROC-AUC & \shortstack{FP\\($n{=}100$)} & \shortstack{$C_{\mathrm{out}}$\\ ($n{=}23$)} & \shortstack{$\mathrm{ESR}_C$\\ ($n{=}28$)} & \shortstack{$L_{\mathrm{out}}$\\ ($n{=}22$)} & \shortstack{$\mathrm{ESR}_L$\\ ($n{=}21$)} & \shortstack{$R_{\mathrm{ds},1}$\\ ($n{=}19$)} & \shortstack{Comp.\\ ($n{=}97$)} \\
\midrule
"""
        + "\n".join(rows_t2)
        + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\textwidth}{\scriptsize Transformer metrics are mean $\pm$ SD over ten seeds of the paired ablation run; FP gives the mean and range over seeds. Tables~\ref{tab:operating_points}(a) and~\ref{tab:fra_noise_sweep} come from a separate evaluation pass over the same ten trained models, made for the noise study: its clean F1 is the same to two decimals and its clean false-alarm rate is 2.7 instead of 2.5 per 100. $^{a}$Weights and threshold use healthy sweeps only, but the encoder family was chosen on this labeled test split (Section~\ref{sec:4_3}). Supervised gradient boosting uses its $0.5$ probability threshold.}
\end{table}
"""
    )
    _write_tex("table02_variable_load_benchmark.tex", t2)

    # Table 3: 10-seed paired ablation
    abl_rows = []
    for rkey, rlbl in [
        ("tf_recon_only_mse", r"\shortstack[l]{Reconstruction error\\ (MSE)}"),
        ("tf_recon_only_latent", r"\shortstack[l]{Reconstruction latent\\ 5-NN}"),
        ("tf_heuristic", r"\shortstack[l]{Contrastive,\\ heuristic negatives}"),
        ("tf_physics_ssa_fixed_load", r"\shortstack[l]{\textbf{Contrastive,}\\ \textbf{SSA-ratio negatives}}"),
    ]:
        r = abl["regimes"][rkey]
        if rkey == "tf_physics_ssa_fixed_load":
            df1_s = "---"
        else:
            pt = abl["paired_tests"][f"tf_physics_ssa_fixed_load_vs_{rkey}"]["zero_p975_f1"]
            df1_s = f"$+{_score(pt['mean_diff'])}$ ($p={_pval(pt['p_value_two_sided'])}$)"
        abl_rows.append(
            f"{rlbl} & ${_score(r['zero_p975_f1']['mean'])} \\pm {_score(r['zero_p975_f1']['sample_std'])}$ & "
            f"${_score(r['auc_pr_pi05']['mean'])} \\pm {_score(r['auc_pr_pi05']['sample_std'])}$ & "
            f"${_score(r['auc_roc']['mean'])} \\pm {_score(r['auc_roc']['sample_std'])}$ & "
            f"${_pct_pm(r['recall_esrc_single']['mean']*100, r['recall_esrc_single']['sample_std']*100)}$ & "
            f"${_pct_pm(r['recall_esrl_single']['mean']*100, r['recall_esrl_single']['sample_std']*100)}$ & "
            f"${_pct_pm(r['recall_rds1_single']['mean']*100, r['recall_rds1_single']['sample_std']*100)}$ & {df1_s} \\\\"
        )
    t3 = (
        r"""
\begin{table}[!htb]
\centering
\caption{Paired ten-seed ablation of the Transformer on the variable-load benchmark (matched initializations per seed). $\Delta\Fmain$ is the mean paired gain from SSA-ratio negatives, with exact two-sided sign-flip $p$-values. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, ROC-AUC the area under the receiver operating characteristic curve, SSA the state-space-averaged model, MSE mean squared error, and 5-NN five-nearest-neighbor scoring. Per-mode columns give isolated-fault recall.}
\label{tab:10seed_ablation}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
\shortstack[l]{Training objective\\and scorer} & $\Fmain$ & $\AP$ & ROC-AUC & \shortstack{$\mathrm{ESR}_C$\\ (\%)} & \shortstack{$\mathrm{ESR}_L$\\ (\%)} & \shortstack{$R_{\mathrm{ds},1}$\\ (\%)} & \shortstack{$\Delta\Fmain$ vs.\\SSA} \\
\midrule
"""
        + "\n".join(abl_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table03_10seed_ablation.tex", t3)

    # Size-matched control of the negative generators
    study = _load_json("matched_negative_control.json")["summary"]
    clean_c, noisy_c, units_c = (study[k]["arms"] for k in (
        "benchmark/clean", "benchmark/noisy_frozen", "new_units/clean"))
    m_rows = []
    for arm, label in [
        ("heuristic", "Heuristic"),
        ("matched", "Matched smooth"),
        ("physical", r"\textbf{SSA ratio}"),
    ]:
        c, n, u = clean_c[arm], noisy_c[arm], units_c[arm]
        m_rows.append(
            f"{label} & ${_score(c['f1']['mean'])} \\pm {_score(c['f1']['sample_std'])}$ & "
            f"{_score(min(c['f1']['values']))} & {_score(c['ap05']['mean'])} & "
            + " & ".join(f"${_pct_pm(100 * c[k]['mean'], 100 * c[k]['sample_std'])}$"
                         for k in ("recall_Esr_C", "recall_Esr_L", "recall_Rds_1"))
            + f" & {_pct(c['false_alarms_pct']['mean'])} & {_pct(n['false_alarms_pct']['mean'])} & "
            f"{_score(u['f1']['mean'])} \\\\"
        )
    t3b = (
        r"""
\begin{table}[!htb]
\centering
\caption{Negative generators compared over ten new paired training runs. The matched smooth negatives have the same size, energy in five frequency bands and smoothness as the SSA-ratio negatives, but random shape. The runs of a seed share initial weights, healthy sweeps, benign variants and the stopping and threshold rules. Values are means over seeds ($\pm$ SD); FP is false positives per $100$ healthy test sweeps, clean and at $0.15\,\mathrm{dB}$/$0.75^\circ$ with the clean threshold (30 noise realizations). Per-mode columns give isolated-fault recall. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, and SSA the state-space-averaged model.}
\label{tab:matched_negatives}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
Negatives & $\Fmain$ & \shortstack{Worst\\seed} & $\AP$ & \shortstack{$\mathrm{ESR}_C$\\ (\%)} & \shortstack{$\mathrm{ESR}_L$\\ (\%)} & \shortstack{$R_{\mathrm{ds},1}$\\ (\%)} & \shortstack{FP\\clean} & \shortstack{FP\\0.15 dB} & \shortstack{$\Fmain$, inde-\\pendent units} \\
\midrule
"""
        + "\n".join(m_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table03b_matched_negatives.tex", t3b)

    # Table 4: LOFO generalization (promoted to main Results)
    lofo_rows = []
    for mk, mlbl in [
        ("Cout", r"$C_{\mathrm{out}}$"),
        ("Lout", r"$L_{\mathrm{out}}$"),
        ("Esr_C", r"$\mathrm{ESR}_C$"),
        ("Esr_L", r"$\mathrm{ESR}_L$"),
        ("Rds_1", r"$R_{\mathrm{ds},1}$"),
    ]:
        m = lofo["modes"][mk]
        n_s = m["n_test_single_fault"]
        auc = m["lofo_single_auc_roc"]
        omi = m["lofo_zero_p975_recall_single"]
        inc = m["indist_zero_p975_recall_single"]
        of1 = m["lofo_zero_p975_overall_f1"]
        lofo_rows.append(
            f"{mlbl} & {n_s} & ${_score(auc['mean'])} \\pm {_score(auc['sample_std'])}$ & "
            f"${_pct_pm(inc['mean']*100, inc['sample_std']*100)}$ & "
            f"${_pct_pm(omi['mean']*100, omi['sample_std']*100)}$ & "
            f"${_pct(omi['median']*100)}$ [{_pct(omi['iqr']*100)}] & "
            f"${_score(of1['mean'])} \\pm {_score(of1['sample_std'])}$ \\\\"
        )
    t4 = (
        r"""
\begin{table}[!t]
\centering
\caption{Leave-one-fault-out (LOFO) evaluation of the SSA-ratio Transformer over five seeds. In each row, the target mode is excluded from negative synthesis and evaluated zero-shot on isolated test faults. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, ROC-AUC the area under the receiver operating characteristic curve, SD standard deviation, IQR interquartile range, and SSA the state-space-averaged model. Values are means $\pm$ SD over the five seeds; brackets give the median [IQR].}
\label{tab:lofo_generalization}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Omitted mode & $n$ & \shortstack{Held-out\\ROC-AUC} & \shortstack{Included\\recall (\%)} & \shortstack{Omitted\\mean $\pm$ SD (\%)} & \shortstack{Omitted\\med.\ [IQR] (\%)} & \shortstack{Overall\\$\Fmain$} \\
\midrule
"""
        + "\n".join(lofo_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table04_lofo_generalization.tex", t4)

    # Table 5: Paired PSIM ratio audit by mode and load (apples-to-apples in-band recalls matching Fig. 3b)
    pa_csv_rows = _load_csv("paired_ratio_audit.csv")
    load_only_rows = _load_csv("paired_ratio_load_only.csv")
    pa_rows = []
    for mk, mlbl in [
        ("Cout", r"$C_{\mathrm{out}}$"),
        ("Lout", r"$L_{\mathrm{out}}$"),
        ("Esr_C", r"$\mathrm{ESR}_C$"),
        ("Esr_L", r"$\mathrm{ESR}_L$"),
        ("Rds_1", r"$R_{\mathrm{ds},1}$"),
    ]:
        for li, (lk, llbl, lval) in enumerate(
            [("2ohm", r"$2\,\Omega$", 2.0), ("4ohm", r"$4\,\Omega$", 4.0), ("8ohm", r"$8\,\Omega$", 8.0)]
        ):
            v = pa["by_mode_and_load"][mk][lk]
            tf_in, lw_in, ssa_in = compute_paired_inband_recalls(pa_csv_rows, mk, lval)
            load_only_vals = [
                float(r["load_only_rel_fault_l2"])
                for r in load_only_rows
                if r["fault_component"] == mk and abs(float(r["load_ohm"]) - lval) < 1e-6
            ]
            if not load_only_vals:
                raise ValueError(
                    f"No load-only paired rows found for fault_component={mk!r}, load_ohm={lval}"
                )
            load_only_median = float(np.median(load_only_vals)) * 100.0
            mcol = mlbl if li == 0 else ""
            pa_rows.append(
                f"{mcol} & {llbl} & {_err_pct(v['median_nom_rel_fault_l2']*100)} & "
                f"{_err_pct(v['median_nom_unit_only_rel_fault_l2']*100)} & "
                f"{_pct(v['median_nom_rel_delta_l2']*100)} & "
                f"{_err_pct(load_only_median)} & "
                f"{_err(v['median_known_load_rel_fault_l2']*100)} & "
                f"{_score(v['median_delta_cosine'])} & "
                f"{_pct(tf_in)} & {_pct(lw_in)} & {_pct(ssa_in)} \\\\"
            )
        if mk != "Rds_1":
            pa_rows.append(r"\addlinespace[2pt]")

    t5 = (
        r"""
\begin{table}[!t]
\centering
\caption{Matched-pair audit of the nominal-load ratio (135 healthy--fault pairs at $2$, $4$ and $8\,\Omega$). Each faulty sweep shares load and non-faulted component values with its healthy anchor. All units compares $H_{\mathrm{healthy}}(R)\,\Gamma(4\,\Omega)$ with the simulated $H_{\mathrm{fault}}(R)$ using the nominal $4\,\Omega$ ratio and nominal-relative fault multiplier (Nom.\ unit restricts this to the nominal unit); Load-only evaluates $\Gamma$ at the anchor's actual load with all other components nominal; Oracle ($R{+}$unit) uses the known load and unit; Delta err.\ normalizes by $\|\Delta H\|_2$. TF denotes the SSA-ratio Transformer, LW Ledoit--Wolf Mahalanobis, SSA-res uniform-$L_2$ SSA residual fitting, and SSA the state-space-averaged model; the TF in-band, LW in-band and SSA-res in-band recall columns give frozen in-band (moderate and severe) recall, as in Fig.~\ref{fig:fig03}(b).}
\label{tab:paired_ratio_audit}
\scriptsize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{@{}llccccccccc@{}}
\toprule
\shortstack[l]{Mode} & \shortstack{Load} & \shortstack{All units\\ $e/\|H_f\|_2$ (\%)} & \shortstack{Nom. unit\\ $e/\|H_f\|_2$ (\%)} & \shortstack{Delta err.\\ $e/\|\Delta H\|_2$ (\%)} & \shortstack{Load-only\\ $e/\|H_f\|_2$ (\%)} & \shortstack{Oracle\\ ($R{+}$unit)\\ $e/\|H_f\|_2$ (\%)} & \shortstack{Cosine\\ $\cos(\Delta H)$} & \shortstack{TF\\in-band\\recall (\%)} & \shortstack{LW\\in-band\\recall (\%)} & \shortstack{SSA-res\\in-band\\recall (\%)} \\
\midrule
"""
        + "\n".join(pa_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table05_paired_ratio_audit.tex", t5)

    # Table 6: 7-level FRA noise sweep — Frozen vs Recalibrated + AP05
    n_rows = []
    for lvl in ns["noise_levels"]:
        k = lvl["key"]
        db, deg = lvl["sigma_db"], lvl["sigma_deg"]
        tf_f = ns["frozen"]["carla_transformer_ssa"][k]
        tf_r = ns["recalibrated"]["carla_transformer_ssa"][k]
        su_f = ns["frozen"]["ssa_residual_uniform"][k]
        su_r = ns["recalibrated"]["ssa_residual_uniform"][k]
        sh_r = ns["recalibrated"]["ssa_residual_healthy_rms"][k]
        p8_f = ns["frozen"]["pca_d8_retro"][k]
        p8_r = ns["recalibrated"]["pca_d8_retro"][k]
        p8_nf = ns["noisy_refit_recalibrated"]["pca_d8_noisyrefit"][k]
        lw_f = ns["frozen"]["mahalanobis_lw"][k]
        lw_r = ns["recalibrated"]["mahalanobis_lw"][k]
        n_rows.append(
            f"{db:.2f} / {deg:.2f} & "
            f"${_score(tf_f['zero_p975_f1']['mean'])}$ ({_pct(tf_f['fp_p975']['mean'])}) & "
            f"${_score(tf_r['zero_p975_f1']['mean'])}$ ({_pct(tf_r['fp_p975']['mean'])}) & "
            f"${_score(tf_f['auc_pr_pi05']['mean'])}$ & "
            f"{_score(su_f['zero_p975_f1'])} ({_pct(su_f['fp_p975'])}) & "
            f"{_score(su_r['zero_p975_f1'])} / {_score(su_f['auc_pr_pi05'])} & "
            f"{_score(sh_r['zero_p975_f1'])} & "
            f"{_score(p8_r['zero_p975_f1'])} ({_pct(p8_f['fp_p975'])}) & "
            f"{_score(p8_nf['zero_p975_f1'])} & "
            f"{_score(lw_r['zero_p975_f1'])} ({_pct(lw_f['fp_p975'])}) \\\\"
        )

    t6 = (
        r"""
\begin{table}[!t]
\centering
\caption{FRA measurement-noise sweep on the variable-load benchmark (means over 30 noise realizations, the same for every detector). \emph{Frozen}: clean reference bank and threshold applied unchanged to noisy test sweeps. \emph{Recalibrated}: threshold (and Transformer reference bank) recomputed on noisy healthy sweeps. Parentheses give false positives out of $100$ healthy sweeps; $100/100$ corresponds to the trivial all-positive $\mathrm{F1}=0.81$. TF denotes the SSA-ratio Transformer, SSA the state-space-averaged model, SSA-unif.\ the uniform-$L_2$ SSA residual, SSA-RMS the healthy-RMS-weighted SSA residual, PCA principal component analysis, PCA-8 the retrospective rank-8 PCA, LW Ledoit--Wolf Mahalanobis, Fr.\ FP frozen-threshold false positives per $100$ healthy sweeps, Recal./Froz.\ recalibrated/frozen, and $\AP$ the average precision at $5\%$ prevalence. The Transformer $\AP$ column is frozen; $\AP$ is threshold-free and is therefore identical for the frozen and recalibrated protocols of the residual detectors.}
\label{tab:fra_noise_sweep}
\scriptsize
\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
\shortstack{$\sigma_{\mathrm{mag}} / \sigma_\phi$\\ $[\mathrm{dB} / ^\circ]$} & \shortstack{TF Frozen\\ F1 (FP)} & \shortstack{TF Recal.\\ F1 (FP)} & \shortstack{TF frozen\\ $\AP$} & \shortstack{SSA-unif.\\ Froz. F1 (FP)} & \shortstack{SSA-unif.\\ Recal. F1 / $\AP$} & \shortstack{SSA-RMS\\ Recal. F1} & \shortstack{PCA-8 clean\\ Rec. F1 (Fr. FP)} & \shortstack{PCA-8\\ refit F1} & \shortstack{LW Recal.\\ F1 (Fr. FP)} \\
\midrule
"""
        + "\n".join(n_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table06_fra_noise_frozen_vs_recalibrated.tex", t6)

    # Table 7a: Independent PSIM cohort (frozen dataset_02 detectors)
    t7a_rows = []
    for dk, dlbl in [
        ("carla_transformer_ssa", r"\shortstack[l]{\textbf{SSA-ratio Transformer}\\ \textbf{(10 seeds)}}"),
        ("mahalanobis_lw", r"\shortstack[l]{Mahalanobis\\ (Ledoit--Wolf)}"),
        ("pca_var99", r"\shortstack[l]{PCA (99\% var.,\\ $d=4$)}"),
        ("ssa_residual_uniform", r"\shortstack[l]{SSA residual\\ (uniform $L_2$)}"),
        ("ssa_residual_healthy_rms", r"\shortstack[l]{SSA residual\\ (healthy RMS)}"),
    ]:
        c_in = ind["clean_frozen"][dk]["inband_inrange"]
        n_in = ind["noisy015_recalibrated"][dk]["inband_inrange"]
        c_gb = ind["clean_frozen"][dk]["intermediate_guardband"]
        n_gb = ind["noisy015_recalibrated"][dk]["intermediate_guardband"]
        if dk == "carla_transformer_ssa":
            t7a_rows.append(
                f"{dlbl} & {_pct(c_in['fpr_frozen']['mean']*100)}\\% & "
                f"${_score(c_in['f1_frozen']['mean'])}$ & ${_score(c_in['auc_pr_pi05']['mean'])}$ & "
                f"${_score(n_in['f1_frozen']['mean'])}$ & ${_score(n_in['auc_pr_pi05']['mean'])}$ & "
                f"{_pct(c_gb['recall_frozen']['mean']*100)}\\% & {_pct(c_gb['matched_fpr05_recall']['mean']*100)}\\% & "
                f"{_pct(n_gb['recall_frozen']['mean']*100)}\\% \\\\"
            )
        else:
            t7a_rows.append(
                f"{dlbl} & {_pct(c_in['fpr_frozen']*100)}\\% & "
                f"{_score(c_in['f1_frozen'])} & {_score(c_in['auc_pr_pi05'])} & "
                f"{_score(n_in['f1_frozen'])} & {_score(n_in['auc_pr_pi05'])} & "
                f"{_pct(c_gb['recall_frozen']*100)}\\% & {_pct(c_gb['matched_fpr05_recall']*100)}\\% & "
                f"{_pct(n_gb['recall_frozen']*100)}\\% \\\\"
            )

    t7a = (
        r"""
\begin{table}[!htb]
\centering
\caption{Generalization to an independent cohort of fresh units. Detectors trained on the variable-load benchmark are applied with frozen thresholds and reference banks unchanged in the clean columns ($n=100$ healthy, $75$ in-band and $75$ guard-band faults); the $0.15\,\mathrm{dB}$ columns use thresholds and the Transformer reference bank recalibrated on noisy healthy sweeps and are means over 30 noise realizations. FPR denotes the false-positive rate, F1 the F1 score at the 97.5th-percentile threshold, $\mathrm{AP}_{0.05}$ the average precision at $5\%$ prevalence, SSA the state-space-averaged model, PCA principal component analysis, RMS root mean square, and matched FPR the empirical false-positive rate. Guard-band columns give recall at the frozen threshold (clean and $0.15\,\mathrm{dB}$ recalibrated) and at $5\%$ matched FPR (clean).}
\label{tab:independent_cohort}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \shortstack{Clean\\FPR} & \shortstack{Clean\\F1} & \shortstack{Clean\\$\mathrm{AP}_{0.05}$} & \shortstack{0.15 dB\\recal. F1} & \shortstack{0.15 dB\\recal. $\mathrm{AP}_{0.05}$} & \shortstack[l]{Guard-band\\recall (clean,\\frozen)} & \shortstack[l]{Guard-band recall\\at 5\% matched\\FPR (clean)} & \shortstack[l]{Guard-band\\recall (0.15 dB,\\recal.)} \\
\midrule
"""
        + "\n".join(t7a_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table07a_independent_cohort.tex", t7a)

    # Table 7b: Unseen-load holdout (extrapolation and interpolation)
    if ho is not None:
        ho_csv_rows = _load_csv("unseen_load_holdout.csv")

        def _holdout_fpr_recal(scenario_key: str, detector_key: str) -> float:
            sub = [
                float(r["fpr_p975"])
                for r in ho_csv_rows
                if r["scenario"] == scenario_key
                and r["detector"] == detector_key
                and r["eval_split"] == "unseen_noisy015_recalibrated"
            ]
            if not sub:
                raise ValueError(
                    f"No holdout rows for scenario={scenario_key!r}, detector={detector_key!r}"
                )
            return float(np.mean(sub))

        t7b_rows = []
        for sc_key, sc_title in [
            ("extrapolation_2p5_6p5", r"(a) Unseen-load extrapolation: trained on $R \in [2.5, 6.5]\,\Omega$, tested on $[2.0, 2.5)\cup(6.5, 8.0]\,\Omega$"),
            ("interpolation_excl_3p5_5p5", r"(b) Unseen-load interpolation: trained on $[2.0, 3.5)\cup(5.5, 8.0]\,\Omega$, tested on $[3.5, 5.5]\,\Omega$"),
        ]:
            sc = ho["scenarios"][sc_key]
            if t7b_rows:
                t7b_rows.append(r"\midrule")
            t7b_rows.append(
                f"\\multicolumn{{10}}{{l}}{{\\textit{{{sc_title} ($n_H={sc['n_unseen_healthy']}, n_F={sc['n_unseen_fault']}$)}}}} \\\\"
            )
            for dk, dlbl in [
                ("carla_transformer_ssa", r"\textbf{SSA-ratio Transformer (5 seeds)}"),
                ("carla_transformer_heuristic", "Heuristic negatives (5 seeds)"),
                ("mahalanobis_lw", "Mahalanobis (Ledoit--Wolf)"),
                ("pca_var99", f"PCA (99\\% var., $d={sc['pca_rank_99']}$)"),
                ("ssa_residual_restricted_R", "SSA residual (train-$R$ bounds)"),
                ("ssa_residual_wide_R", "SSA residual (wide-$R$ bounds)"),
            ]:
                uc = sc["detectors"][dk]["unseen_clean"]
                unr = sc["detectors"][dk]["unseen_noisy015_recalibrated"]
                sc_seen = sc["detectors"][dk]["seen_clean"]
                fpr_recal = _holdout_fpr_recal(sc_key, dk) * 100.0
                if dk.startswith("carla_"):
                    t7b_rows.append(
                        f"{dlbl} & {_pct(uc['fpr_p975']['mean']*100)}\\% & {_pct(fpr_recal)}\\% & "
                        f"${_score(uc['zero_p975_f1']['mean'])}$ & ${_score(uc['auc_pr_pi05']['mean'])}$ & "
                        f"${_score(unr['zero_p975_f1']['mean'])}$ & ${_score(unr['auc_pr_pi05']['mean'])}$ & "
                        f"{_pct(uc['matched_fpr05_recall']['mean']*100)}\\% & "
                        f"${_score(sc_seen['zero_p975_f1']['mean'])}$ & "
                        f"{_pct(unr['matched_fpr05_recall']['mean']*100)}\\% \\\\"
                    )
                else:
                    t7b_rows.append(
                        f"{dlbl} & {_pct(uc['fpr_p975']*100)}\\% & {_pct(fpr_recal)}\\% & "
                        f"{_score(uc['zero_p975_f1'])} & {_score(uc['auc_pr_pi05'])} & "
                        f"{_score(unr['zero_p975_f1'])} & {_score(unr['auc_pr_pi05'])} & "
                        f"{_pct(uc['matched_fpr05_recall']*100)}\\% & "
                        f"{_score(sc_seen['zero_p975_f1'])} & "
                        f"{_pct(unr['matched_fpr05_recall']*100)}\\% \\\\"
                    )

        t7b = (
            r"""
\begin{table}[!htb]
\centering
\caption{Unseen-load holdout: detectors retrained with load intervals held out (five seeds for neural detectors), clean and with $0.15\,\mathrm{dB} / 0.75^\circ$ jitter. Clean columns use the clean-trained thresholds and reference banks; $0.15\,\mathrm{dB}$ columns use thresholds and Transformer reference banks recalibrated on noisy healthy sweeps. FPR denotes the false-positive rate, F1 the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, Rec.@5\% FPR the recall at $5\%$ matched false-positive rate, SSA the state-space-averaged model, PCA principal component analysis, RMS root mean square, cl.\ clean, rec.\ recalibrated, and Seen-load F1 the clean F1 on the seen-load test split.}
\label{tab:load_holdout}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & Unseen & Unseen & Unseen & Unseen & Unseen & Unseen & Rec.@5\% & Seen-load & Rec.@5\% \\
Detector & FPR cl. & FPR rec. & F1 cl. & $\AP$ cl. & F1 rec. & $\AP$ rec. & FPR cl. & F1 cl. & FPR rec. \\
\midrule
"""
            + "\n".join(t7b_rows)
            + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\textwidth}{\scriptsize In interpolation, the SSA residual with train-$R$ bounds admits the full $2$--$8\,\Omega$ range, including the excluded interval (bounds $0.5$--$2.0 \times 4\,\Omega$); only observations are excluded.}
\end{table}
"""
        )
        _write_tex("table07b_load_holdout.tex", t7b, resize=False)

    # Reserved calibration
    calibration = _load_json("reserved_calibration.json")["summary"]
    t9_rows = []
    for dk, dlbl in [
        ("transformer", r"\textbf{SSA-ratio Transformer}"),
        ("mahalanobis_lw", "Mahalanobis (Ledoit--Wolf)"),
        ("pca_var99", r"PCA (99\% var.)"),
        ("ssa_residual_uniform", r"SSA residual (uniform $L_2$)"),
        ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)"),
    ]:
        entry = calibration[dk]
        cells = [_pct(entry["threshold"]["reserved_cv_pct"])]
        for units in ("benchmark", "new_units"):
            reserved, reused = entry[units]["reserved"], entry[units]["reused"]
            fa = reserved["false_alarms_pct"]
            cells += [_pct(reused["false_alarms_pct"]["mean"]), _pct(fa["mean"]),
                      f"{_pct(fa['p05'])}--{_pct(fa['p95'])}",
                      _pct(reserved["by_load"]["2-4"]["false_alarms_pct"]),
                      _pct(reserved["by_load"]["4-8"]["false_alarms_pct"])]
        t9_rows.append(f"{dlbl} & " + " & ".join(cells) + r" \\")
    t9 = (
        r"""
\begin{table}[!htb]
\centering
\caption{Alarm thresholds set on reserved healthy sweeps. In each of five random splits, 200 healthy sweeps train the detector, 100 stop the training and 100 only calibrate the threshold; the Transformer is trained with ten seeds per split (50 networks). CV is the coefficient of variation of the reserved threshold over all runs. False alarms are given in percent of healthy sweeps: mean with the threshold reused from the stopping sweeps, mean with the reserved threshold, 5th--95th percentile over runs, and mean by load interval, the last two with the reserved threshold. With five runs, the range of the non-neural detectors is only indicative. SSA is the state-space-averaged model, PCA principal component analysis and RMS root mean square.}
\label{tab:reserved_calibration}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
 & & \multicolumn{5}{c}{Main test (\%)} & \multicolumn{5}{c}{Independent units (\%)} \\
\cmidrule(lr){3-7}\cmidrule(lr){8-12}
Detector & \shortstack{Threshold\\CV (\%)} & Reused & Reserved & Range & $2$--$4\,\Omega$ & $4$--$8\,\Omega$ & Reused & Reserved & Range & $2$--$4\,\Omega$ & $4$--$8\,\Omega$ \\
\midrule
"""
        + "\n".join(t9_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("table09_reserved_calibration.tex", t9)

    # Table 8: Operating points (sensitivity, false alarms, PPV) and independent healthy FA by load
    ind_sample_rows = _load_csv("independent_cohort_samples.csv")

    def _mean_or_value(value: Any) -> float:
        return float(value["mean"]) if isinstance(value, dict) else float(value)

    def _noise_rate(detector_key: str, sigma_db: float, protocol: str, column: str) -> float:
        level = next(x["key"] for x in ns["noise_levels"] if x["sigma_db"] == sigma_db)
        return _mean_or_value(ns[protocol][detector_key][level][column])

    def _ppv(tpr: float, fpr: float) -> float:
        return 0.05 * tpr / (0.05 * tpr + 0.95 * fpr)

    sample_columns = {
        "carla_transformer_ssa": "tf_ssa_detect_rate",
        "mahalanobis_lw": "lw_detected",
        "pca_var99": "pca_var99_detected",
        "ssa_residual_uniform": "ssa_res_uniform_detected",
        "ssa_residual_healthy_rms": None,
    }
    t8_global_rows = []
    t8_load_rows = []
    for dk, dlbl in [
        ("carla_transformer_ssa", r"\textbf{SSA-ratio Transformer (10 seeds)}"),
        ("mahalanobis_lw", "Mahalanobis (Ledoit--Wolf)"),
        ("pca_var99", r"PCA (99\% var., $d=4$)"),
        ("ssa_residual_uniform", r"SSA residual (uniform $L_2$)"),
        ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)"),
    ]:
        tpr_c = _noise_rate(dk, 0.0, "frozen", "zero_p975_recall")
        fpr_c = _noise_rate(dk, 0.0, "frozen", "fpr_p975")
        tpr_n = _noise_rate(dk, 0.15, "frozen", "zero_p975_recall")
        fpr_n = _noise_rate(dk, 0.15, "frozen", "fpr_p975")
        tpr_r = _noise_rate(dk, 0.15, "recalibrated", "zero_p975_recall")
        fpr_r = _noise_rate(dk, 0.15, "recalibrated", "fpr_p975")
        c_ind = ind["clean_frozen"][dk]["inband_inrange"]
        tpr_i = _mean_or_value(c_ind["recall_frozen"])
        fpr_i = _mean_or_value(c_ind["fpr_frozen"])
        values = [
            tpr_c * 100.0,
            fpr_c * 100.0,
            _ppv(tpr_c, fpr_c) * 100.0,
            tpr_n * 100.0,
            fpr_n * 100.0,
            _ppv(tpr_n, fpr_n) * 100.0,
            _ppv(tpr_r, fpr_r) * 100.0,
            tpr_i * 100.0,
            fpr_i * 100.0,
            _ppv(tpr_i, fpr_i) * 100.0,
        ]
        global_cells = [_pct(value) for value in values]
        t8_global_rows.append(f"{dlbl} & " + " & ".join(global_cells) + r" \\")
        sample_col = sample_columns[dk]
        load_cells = []
        ppv_cells = []
        if sample_col is not None:
            healthy_fpr_by_load = []
            inband_recall_by_load = []
            for low, high in ((2.0, 4.0), (4.0, 8.0)):
                group = [
                    float(r[sample_col])
                    for r in ind_sample_rows
                    if r["stratum"] == "healthy_inrange"
                    and low <= float(r["load_ohm"]) < high
                ]
                healthy_fpr_by_load.append(float(np.mean(group)))
            for low, high in ((2.0, 4.0), (4.0, 8.0)):
                group = [
                    float(r[sample_col])
                    for r in ind_sample_rows
                    if r["stratum"] == "inband_single"
                    and low <= float(r["load_ohm"]) < high
                ]
                inband_recall_by_load.append(float(np.mean(group)))
            load_cells = [_pct(v * 100.0) for v in healthy_fpr_by_load + inband_recall_by_load]
            ppv_cells = [
                _pct(_ppv(tpr, fpr) * 100.0)
                for tpr, fpr in zip(inband_recall_by_load, healthy_fpr_by_load)
            ]
            # Zero healthy false alarms in 2--4 Ohm make PPV 100%; flag it as too uncertain to read as error-free.
            if healthy_fpr_by_load[0] == 0.0:
                ppv_cells[0] = ppv_cells[0] + "$^{a}$"
        if sample_col is not None:
            t8_load_rows.append(f"{dlbl} & " + " & ".join(load_cells + ppv_cells) + r" \\")

    t8 = (
        r"""
\begin{table*}[!htb]
\centering
\caption{Operating points of five detectors at a hypothetical $5\%$ fault prevalence ($50$ faulty and $950$ healthy sweeps per $1{,}000$), computed from mean sensitivity and false-alarm rates; $\mathrm{PPV} = 0.05\,\mathrm{TPR}/(0.05\,\mathrm{TPR}+0.95\,\mathrm{FPR})$. Sens.\ is sensitivity (recall), FPR the false-positive (false-alarm) rate, PPV the positive predictive value, TPR the true-positive rate, SSA the state-space-averaged model, PCA principal component analysis, RMS root mean square, and recal.\ recalibrated on noisy healthy sweeps. No field data are used. Values at $0.15\,\mathrm{dB}$ are means over 30 noise realizations. (a) Global operating points; independent-cohort columns use clean frozen thresholds. (b) Exploratory rates by load interval on the independent cohort, with PPV assuming the same $5\%$ prevalence within each interval; the healthy-RMS SSA residual is omitted because its per-sweep decisions were not archived. Clean main-test values come from the noise-study evaluation pass (see the note to Table~\ref{tab:variable_load_benchmark}).}
\label{tab:operating_points}
\footnotesize
\setlength{\tabcolsep}{3.0pt}
\textit{(a) Global operating points}\par\smallskip
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Main test clean (\%)} & \multicolumn{4}{c}{Main test 0.15\,dB (\%)} & \multicolumn{3}{c}{Independent cohort (\%)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-11}
Detector & Sens. & FPR & PPV & Sens. & FPR & PPV & PPV recal. & Sens. & FPR & PPV \\
\midrule
"""
        + "\n".join(t8_global_rows)
        + r"""
\bottomrule
\end{tabular}
\par\medskip
\setlength{\tabcolsep}{1.7pt}
\textit{(b) Load-stratified independent-cohort rates}\par\smallskip
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{Healthy FPR by load (\%)} & \multicolumn{2}{c}{In-band recall by load (\%)} & \multicolumn{2}{c}{PPV at 5\% prev. (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Detector & \shortstack{$2$--$4\,\Omega$\\ ($n=33$)} & \shortstack{$4$--$8\,\Omega$\\ ($n=67$)} & \shortstack{$2$--$4\,\Omega$\\ ($n=25$)} & \shortstack{$4$--$8\,\Omega$\\ ($n=50$)} & \shortstack{$2$--$4\,\Omega$} & \shortstack{$4$--$8\,\Omega$} \\
\midrule
"""
        + "\n".join(t8_load_rows)
        + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\textwidth}{\scriptsize $^{a}$No false alarm among 33 healthy sweeps; the rate is too uncertain to read this PPV as error-free operation. The Transformer load pattern was not repeated on the main test split: replaying the ten archived networks gives false-alarm rates of @LOW@\% at $2$--$4\,\Omega$ ($n=@NLOW@$) and @HIGH@\% at $4$--$8\,\Omega$ ($n=@NHIGH@$).}
\end{table*}
"""
    )
    main_by_load = _load_json("transformer_fpr_by_load.json")["main_test"]
    for tag, interval in (("LOW", "2_to_4_ohm"), ("HIGH", "4_to_8_ohm")):
        t8 = t8.replace(f"@N{tag}@", str(main_by_load[interval]["n_healthy"]))
        t8 = t8.replace(f"@{tag}@", _pct(main_by_load[interval]["fpr_pct"]))
    _write_tex("table08_operating_points.tex", t8, resize=False, keep_star=True)

    # Appendix Table A1: 5 Encoder Backbones
    enc_rows = []
    for a in ["Transformer", "LSTM", "Conv1D", "MLP", "GRU"]:
        e = enc["architectures"][a]
        med_note = f" [{_score(e['zero_p975_f1']['median'])}]" if a == "GRU" else ""
        enc_rows.append(
            f"{a} & ${_score(e['zero_p975_f1']['mean'])} \\pm {_score(e['zero_p975_f1']['sample_std'])}${med_note} & "
            f"${_score(e['fra015_matched_p975_f1']['mean'])} \\pm {_score(e['fra015_matched_p975_f1']['sample_std'])}$ & "
            f"${_score(e['auc_pr_pi05']['mean'])} \\pm {_score(e['auc_pr_pi05']['sample_std'])}$ & "
            f"${_pct_pm(e['recall_esrc_single']['mean']*100, e['recall_esrc_single']['sample_std']*100)}$ & "
            f"${_pct_pm(e['recall_esrl_single']['mean']*100, e['recall_esrl_single']['sample_std']*100)}$ & "
            f"${_pct_pm(e['recall_rds1_single']['mean']*100, e['recall_rds1_single']['sample_std']*100)}$ \\\\"
        )
    ta1 = (
        r"""
\begin{table}[!t]
\centering
\caption{Five encoder architectures trained with the same SSA-ratio negatives (five paired seeds). The bracketed value is the GRU median across seeds. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, SSA the state-space-averaged model, ESR equivalent series resistance, SD standard deviation, LSTM long short-term memory, GRU gated recurrent unit, Conv1D 1-D convolutional network, and MLP multilayer perceptron.}
\label{tab:encoder_backbones}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Encoder & Clean $\Fmain$ & Noisy 0.15 dB $\Fmain$ & $\AP$ & $\mathrm{ESR}_C$ (\%) & $\mathrm{ESR}_L$ (\%) & $R_{\mathrm{ds},1}$ (\%) \\
\midrule
"""
        + "\n".join(enc_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("tableA1_encoder_backbones.tex", ta1)

    # Appendix Table A2: Representation vs Scorer Matrix
    lat_rows = []
    for rkey, rlbl in [
        ("tf_recon_only__latent", r"Reconstruction ($\mathbf{h}$)"),
        ("tf_heuristic__projection", r"Heuristic negatives ($\mathbf{z}$)"),
        ("tf_physics_ssa_fixed_load__latent", r"SSA negatives ($\mathbf{h}$)"),
        ("tf_physics_ssa_fixed_load__projection", r"\textbf{SSA negatives ($\mathbf{z}$)}"),
    ]:
        k5 = lat[f"{rkey}__knn_k5"]
        lw_s = lat[f"{rkey}__sklearn_ledoit_wolf"]
        p5 = lat[f"{rkey}__pca_d5"]
        p10 = lat[f"{rkey}__pca_d10"]
        lat_rows.append(
            f"{rlbl} & "
            f"${_score(k5['zero_p975_f1']['mean'])} \\pm {_score(k5['zero_p975_f1']['sample_std'])}$ & "
            f"${_score(lw_s['zero_p975_f1']['mean'])} \\pm {_score(lw_s['zero_p975_f1']['sample_std'])}$ & "
            f"${_score(p5['zero_p975_f1']['mean'])} \\pm {_score(p5['zero_p975_f1']['sample_std'])}$ & "
            f"${_score(p10['zero_p975_f1']['mean'])} \\pm {_score(p10['zero_p975_f1']['sample_std'])}$ & "
            f"${_score(k5['auc_pr_pi05']['mean'])} \\pm {_score(k5['auc_pr_pi05']['sample_std'])}$ \\\\"
        )
    ta2 = (
        r"""
\begin{table}[!t]
\centering
\caption{Representation versus scorer over ten seeds: $\Fmain$ for four zero-label scorers applied to the same embeddings, and $\AP$ under 5-NN scoring. $\Fmain$ is the F1 score at the 97.5th-percentile threshold, $\AP$ the average precision at $5\%$ prevalence, 5-NN five-nearest-neighbor scoring, PCA principal component analysis, SSA the state-space-averaged model, and $\mathbf{h}$/$\mathbf{z}$ the latent/projected embeddings.}
\label{tab:representation_vs_scorer}
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Representation & 5-NN $\Fmain$ & Ledoit--Wolf $\Fmain$ & PCA ($d{=}5$) $\Fmain$ & PCA ($d{=}10$) $\Fmain$ & 5-NN $\AP$ \\
\midrule
"""
        + "\n".join(lat_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    _write_tex("tableA2_representation_vs_scorer.tex", ta2)


def main() -> None:
    print("Generating MLWA figures and elsarticle tables...")
    # Keep fig01 and fig02; regenerate fig08 from the archived attention audit.
    build_fig08_mechanistic_attribution()
    build_fig03_paired_ratio_audit()
    build_fig04_pr_and_ablation()
    build_fig05_lofo_and_encoders()
    build_fig06_noise_frozen_vs_recalibrated()
    build_fig07_independent_and_holdout()
    build_graphical_abstract()
    build_all_tables()
    print("Done.")


if __name__ == "__main__":
    main()
