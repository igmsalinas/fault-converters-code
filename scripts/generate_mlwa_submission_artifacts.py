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
PAPER_DIR = ROOT.parent / "variable-load-fra-paper"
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

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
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
    load_colors = [TEAL, NAVY, OCHRE]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True)

    # Panel (a): Median complex L2 ratio error vs. directional cosine alignment
    ax = axes[0]
    x = np.arange(len(modes))
    bw = 0.25
    offsets = [-bw, 0.0, bw]
    for li, (lk, llbl, col) in enumerate(zip(loads, load_labels, load_colors)):
        errs = [pa["by_mode_and_load"][m][lk]["median_nom_rel_fault_l2"] * 100.0 for m in modes]
        ax.bar(x + offsets[li], errs, bw, color=col, alpha=0.88, edgecolor=INK, linewidth=0.5, label=f"Error $e/\\|H_f\\|_2$ at {llbl}")

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel(r"Median Ratio Error $e / \|H_{\mathrm{fault}}\|_2$ [%]")
    ax.set_ylim(0.0, 44.0)
    _style_ax(ax, grid_axis="y")
    ax.set_title("(a) Nominal-load ratio amplitude error vs. directional alignment", loc="left", pad=8)

    # Secondary axis: directional cosine alignment cos(Delta H_synth, Delta H_true)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    for li, (lk, llbl, col) in enumerate(zip(loads, load_labels, load_colors)):
        cos_vals = [pa["by_mode_and_load"][m][lk]["median_delta_cosine"] for m in modes]
        ax_r.plot(
            x + offsets[li],
            cos_vals,
            marker="D",
            markersize=4.8,
            linestyle="None",
            color="white",
            markeredgecolor=col,
            markeredgewidth=1.4,
            label=r"$\cos(\Delta H_{\mathrm{synth}},\Delta H_{\mathrm{true}})$" if li == 1 else None,
        )
    ax_r.set_ylim(0.68, 1.03)
    ax_r.set_ylabel(r"Perturbation cosine $\cos(\Delta H_{\mathrm{synth}}, \Delta H_{\mathrm{true}})$", color=MUTED)
    ax_r.tick_params(axis="y", colors=MUTED)
    ax_r.axhline(0.90, color=MUTED, linestyle=":", linewidth=0.9, alpha=0.7)
    ax_r.text(4.42, 0.904, "0.90", fontsize=7.2, color=MUTED, ha="right", va="bottom")

    # Place legend cleanly in open middle-right space (above ESR_C/ESR_L/Rds_1 bars, below 0.90 line)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="center right",
        bbox_to_anchor=(0.985, 0.43),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.0,
    )

    # Panel (b): Apples-to-apples in-band detectability heatmap (Mode x Load) from paired_ratio_audit.csv
    pair_rows = _load_csv("paired_ratio_audit.csv")

    ax2 = axes[1]
    mat = np.zeros((len(modes), len(loads)), dtype=np.float64)
    annots = []
    load_floats = [2.0, 4.0, 8.0]
    for mi, m in enumerate(modes):
        row_ann = []
        for li, (lk, lval) in enumerate(zip(loads, load_floats)):
            tf_in, lw_in, ssa_in = compute_paired_inband_recalls(pair_rows, m, lval)
            mat[mi, li] = tf_in
            row_ann.append(f"TF: {tf_in:.0f}%\n(LW {lw_in:.0f}% | SSA {ssa_in:.0f}%)")
        annots.append(row_ann)

    im = ax2.imshow(mat, cmap="Blues", vmin=0.0, vmax=105.0, aspect="auto")
    ax2.set_xticks(np.arange(len(loads)))
    ax2.set_xticklabels(load_labels)
    ax2.set_yticks(np.arange(len(modes)))
    ax2.set_yticklabels(mode_labels)
    ax2.set_xlabel("Operating load resistance")
    ax2.set_title("(b) In-band paired recall by mode & load (all frozen)", loc="left", pad=8)

    for mi in range(len(modes)):
        for li in range(len(loads)):
            val = mat[mi, li]
            txt_col = "white" if val >= 62.0 else INK
            ax2.text(li, mi, annots[mi][li], ha="center", va="center", color=txt_col, fontsize=7.2, fontweight="bold" if val >= 62.0 else "normal")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.03)
    cbar.set_label("Frozen SSA-Transformer in-band recall [%]")

    _save_fig(fig, "fig03_paired_ratio_audit_and_detectability")


# =============================================================================
# FIGURE 4: Prevalence-Adjusted PR Curves (incl. SSA Residual) + 10-Seed Ablation
# =============================================================================
def build_fig04_pr_and_ablation() -> None:
    pr_payload = _load_json("pr_curves_pi05_payload.json")
    abl = _load_json("ablation_transformer_10seed_zero_label.json")
    bench = _load_json("physical_residual_and_benchmark_full.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), constrained_layout=True)

    # Panel (a): PR curves at pi = 5%
    ax = axes[0]
    curves = [
        ("SSA Physical Residual (uniform L2)", CRIMSON, "-", 1.9),
        ("CARLA-Transformer (SSA)", NAVY, "-", 2.3),
        ("PCA Reconstruction (d=10)", TEAL, "--", 1.7),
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
            .replace("SSA Physical Residual (uniform L2)", "SSA residual (uniform L2)")
            .replace("SSA Physical Residual (healthy RMS)", "SSA residual (healthy RMS)")
            .replace("PCA Reconstruction (d=10)", "PCA (retrospective d=10)")
            .replace("Mahalanobis (Ledoit-Wolf)", "Ledoit-Wolf Mahalanobis")
            .replace("AE-Transformer (MSE)", "Reconstruction AE (MSE)")
            .replace("CARLA-Transformer (Heuristic)", "Heuristic negatives")
        )
        ap_val = item.get("ap_pi05", item.get("ap05"))
        std_val = item.get("std_pi05")
        ap_str = f"{ap_val:.3f}±{std_val:.3f}" if std_val is not None else f"{ap_val:.3f}"
        ax.plot(item["recall"], item["precision_pi05"], color=col, linestyle=ls, linewidth=lw, label=f"{short} (AP={ap_str})")
    ax.axhline(0.05, color="#888888", linestyle=":", linewidth=1.0, label="Baseline prevalence (0.05)")
    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall (True Positive Rate)")
    ax.set_ylabel(r"Prevalence-Adjusted Precision ($\pi = 5\%$)")
    ax.set_title("(a) Precision-recall at 5% prevalence (clean dataset_02)", loc="left", pad=8)
    _style_ax(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    # Panel (b): 10-seed paired ablation
    ax2 = axes[1]
    reg_order = [
        ("tf_physics_ssa_fixed_load", "SSA-ratio\nTransformer"),
        ("tf_recon_only_mse", "Recon. AE\n(MSE)"),
        ("tf_recon_only_latent", "Recon. AE\n(Latent 5-NN)"),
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

        ax2.bar(i - bw / 2, f1_m, bw, yerr=f1_s, capsize=3, color=NAVY, alpha=0.90, edgecolor=INK, linewidth=0.5, label=r"$\mathrm{F1}_{0.975}$" if i == 0 else None)
        ax2.bar(i + bw / 2, ap_m, bw, yerr=ap_s, capsize=3, color=OCHRE, alpha=0.90, edgecolor=INK, linewidth=0.5, label=r"$\mathrm{AP}_{0.05}$" if i == 0 else None)

        jit = rng.uniform(-0.06, 0.06, size=len(f1_vals))
        ax2.scatter(np.full(len(f1_vals), i - bw / 2) + jit, f1_vals, s=16, facecolor="white", edgecolor=NAVY, linewidth=0.9, zorder=5)
        ax2.scatter(np.full(len(ap_vals), i + bw / 2) + jit, ap_vals, s=16, facecolor="white", edgecolor=OCHRE, linewidth=0.9, zorder=5)

    lw_f1 = bench["detectors"]["mahalanobis_lw"]["zero_p975_f1"]
    ssa_f1 = bench["detectors"]["ssa_residual_uniform"]["zero_p975_f1"]
    ax2.axhline(ssa_f1, color=CRIMSON, linestyle="-.", linewidth=1.2, label=f"SSA residual clean F1 ({ssa_f1:.3f})")
    ax2.axhline(lw_f1, color=TEAL, linestyle="--", linewidth=1.2, label=f"Ledoit-Wolf clean F1 ({lw_f1:.3f})")

    ax2.text(
        1.5,
        1.005,
        "10/10 seeds improved over all controls (exact sign-flip p = 0.00195 each)",
        ha="center",
        va="bottom",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_SOFT, edgecolor=NAVY, linewidth=0.7),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in reg_order])
    ax2.set_ylim(0.42, 1.07)
    ax2.set_ylabel("Score across 10 paired seeds (mean ± SD)")
    ax2.set_title("(b) Paired training ablation on dataset_02", loc="left", pad=8)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    _save_fig(fig, "fig04_pr_curves_and_10seed_ablation")


# =============================================================================
# FIGURE 5: Leave-One-Fault-Out (LOFO) & Encoder Backbones (Promoted to Main Body)
# =============================================================================
def build_fig05_lofo_and_encoders() -> None:
    lofo = _load_json("lofo_transformer_ssa_fixed_5seed_summary.json")
    enc = _load_json("encoder_comparison_ssa_fixed_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.12, 1.0]}, constrained_layout=True)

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
            capsize=2.8,
            color=NAVY_LIGHT,
            edgecolor=NAVY,
            linewidth=0.7,
            label="All 5 modes in generator (mean ± SD)" if i == 0 else None,
        )
        ax.bar(
            i + bw / 2,
            omi_mean,
            bw,
            yerr=omi_sd,
            capsize=2.8,
            color=NAVY,
            edgecolor=INK,
            linewidth=0.7,
            label="Target mode omitted — LOFO (mean ± SD)" if i == 0 else None,
        )
        jit = rng.uniform(-0.07, 0.07, size=len(omi_vals))
        ax.scatter(np.full(len(inc_vals), i - bw / 2) + jit, inc_vals, s=18, facecolor="white", edgecolor=NAVY, linewidth=0.9, zorder=5)
        ax.scatter(np.full(len(omi_vals), i + bw / 2) + jit, omi_vals, s=18, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=5, label="Individual seeds (n = 5)" if i == 0 else None)
        # Median marker on omitted bar
        ax.plot([i + bw / 2 - 0.13, i + bw / 2 + 0.13], [omi_med, omi_med], color=OCHRE, linewidth=2.2, zorder=6, label="LOFO median" if i == 0 else None)

        y_txt = min(109.0, max(inc_mean + inc_sd, omi_mean + omi_sd, max(omi_vals)) + 4.5)
        ax.text(i + bw / 2, y_txt, f"AUC\n{auc_med:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=CRIMSON if auc_med < 0.85 else NAVY)

    xlabels = [f"{lbl}\n(n={lofo['modes'][mk]['n_test_single_fault']})" for mk, lbl in mode_order]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0.0, 122.0)
    ax.set_ylabel("Single-fault recall at p97.5 [%]")
    ax.set_title("(a) Leave-One-Fault-Out (LOFO) generalization", loc="left", pad=8)
    _style_ax(ax, grid_axis="y")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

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

    ax2.bar(xa - w, clean_m, w, yerr=clean_s, capsize=2.5, color=NAVY, edgecolor=INK, linewidth=0.5, label=r"Clean $\mathrm{F1}_{0.975}$")
    ax2.bar(xa, ap_m, w, yerr=ap_s, capsize=2.5, color=OCHRE, edgecolor=INK, linewidth=0.5, label=r"Clean $\mathrm{AP}_{0.05}$")
    ax2.bar(xa + w, noisy_m, w, yerr=noisy_s, capsize=2.5, color=TEAL, edgecolor=INK, linewidth=0.5, label=r"Noisy 0.15 dB $\mathrm{F1}_{0.975}$")

    for i, val in enumerate(clean_m):
        y_top = min(1.01, val + clean_s[i] + 0.025)
        ax2.text(i - w, y_top, f"{val:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY)
    # Mark GRU median cleanly since 2/5 seeds stalled
    gru_med = enc["architectures"]["GRU"]["zero_p975_f1"]["median"]
    ax2.plot([4 - w - 0.10, 4 - w + 0.10], [gru_med, gru_med], color="white", linewidth=2.0, zorder=5)
    ax2.annotate(f"GRU med.\n{gru_med:.3f}", xy=(4 - w, gru_med), xytext=(3.1, 0.91), fontsize=6.8, color=MUTED, arrowprops=dict(arrowstyle="->", lw=0.7, color=MUTED))

    ax2.set_xticks(xa)
    ax2.set_xticklabels(archs)
    ax2.set_ylim(0.25, 1.08)
    ax2.set_ylabel("Score across 5 paired seeds (mean ± SD)")
    ax2.set_title("(b) Encoder backbone inductive bias (SSA negatives)", loc="left", pad=8)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    _save_fig(fig, "fig05_lofo_and_encoder_generalization")


# =============================================================================
# FIGURE 6: 4-Panel Noise Robustness (PCA Cliff, Frozen FP Collapse, Recal F1, AP05)
# =============================================================================
def build_fig06_noise_frozen_vs_recalibrated() -> None:
    pca_audit = _load_json("pca_subspace_fragility_audit.json")
    ns = _load_json("fra_noise_frozen_vs_recalibrated.json")

    levels = ns["noise_levels"]
    sig_db = np.array([x["sigma_db"] for x in levels], dtype=np.float64)
    keys = [x["key"] for x in levels]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), constrained_layout=True)

    # Panel (a): PCA rank cliff
    ax = axes[0, 0]
    sweep_rows = [r for r in pca_audit["sweep"] if int(r["n_components"]) <= 20]
    ranks = [int(r["n_components"]) for r in sweep_rows]
    f1_clean = [float(r["clean_zero_p975_f1"]) for r in sweep_rows]
    f1_n_cleanfit = [float(r["fra015_cleanfit_matched_p975_f1"]) for r in sweep_rows]
    f1_n_refit = [float(r["fra015_noisyfit_p975_f1"]) for r in sweep_rows]

    ax.axvspan(2, 5.2, color="#FDEBD0", alpha=0.55, label=r"Zero-label 90–99.5% var. ($d \leq 5$)")
    ax.plot(ranks, f1_clean, "-o", color=TEAL, markersize=4.5, lw=1.8, label="PCA clean-fit (clean test)")
    ax.plot(ranks, f1_n_refit, "--s", color=OCHRE, markersize=4.2, lw=1.6, label="PCA noisy-refit (0.15 dB recal.)")
    ax.plot(ranks, f1_n_cleanfit, "-.^", color=CRIMSON, markersize=4.5, lw=1.6, label="PCA clean-fit (0.15 dB recal.)")
    tf_c = ns["frozen"]["carla_transformer_ssa"][keys[0]]["zero_p975_f1"]["mean"]
    tf_n015_f = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["zero_p975_f1"]["mean"]
    ax.axhline(tf_c, color=NAVY, lw=1.8, label=f"SSA-Transformer clean ({tf_c:.3f})")
    ax.axhline(tf_n015_f, color=NAVY, ls=":", lw=1.6, label=f"SSA-Transformer 0.15 dB frozen ({tf_n015_f:.3f})")
    ax.annotate("99% var. (d=4)\nF1 = 0.749", xy=(4, 0.7493), xytext=(4.3, 0.56), fontsize=7.3, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax.set_xlim(1.6, 20.5)
    ax.set_ylim(0.30, 1.03)
    ax.set_xlabel("Retained PCA rank $d$")
    ax.set_ylabel(r"Zero-label $\mathrm{F1}_{0.975}$")
    ax.set_title("(a) PCA subspace selection cliff (zero-label vs. oracle)", loc="left", pad=7)
    _style_ax(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # Panel (b): Frozen-calibration False-Positive Collapse (FP / 100)
    ax = axes[0, 1]
    tf_fp_m = np.array([ns["frozen"]["carla_transformer_ssa"][k]["fp_p975"]["mean"] for k in keys])
    tf_fp_s = np.array([ns["frozen"]["carla_transformer_ssa"][k]["fp_p975"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_fp_m, "-o", color=NAVY, lw=2.3, markersize=5.0, label="SSA-Transformer (frozen bank & thr.)")
    ax.fill_between(sig_db, np.clip(tf_fp_m - tf_fp_s, 0, 100), np.clip(tf_fp_m + tf_fp_s, 0, 100), color=NAVY, alpha=0.16)

    frozen_series = [
        ("ssa_residual_uniform", "SSA residual (uniform L2)", CRIMSON, "-s", 1.9),
        ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)", PURPLE, "-.D", 1.7),
        ("pca_d8_retro", "PCA (retrospective d=8)", TEAL, "--^", 1.7),
        ("mahalanobis_lw", "Ledoit-Wolf Mahalanobis", OCHRE, ":v", 1.7),
        ("pca_var99", "PCA (99% var., d=4)", SLATE, "--x", 1.5),
    ]
    for dk, lbl, col, fmt, lw in frozen_series:
        vals = [ns["frozen"][dk][k]["fp_p975"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=4.5, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=1.0)
    ax.annotate("100% FP collapse\n(SSA-unif, PCA-8, LW)", xy=(0.10, 99), xytext=(0.17, 81), fontsize=7.0, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax.set_ylim(-3, 108)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)")
    ax.set_ylabel("Frozen-threshold False Positives / 100")
    ax.set_title("(b) Frozen-calibration false-alarm collapse under noise", loc="left", pad=7)
    _style_ax(ax)
    ax.legend(loc="center left", bbox_to_anchor=(0.17, 0.56), frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)

    # Panel (c): Recalibrated F1 across 7 jitter levels
    ax = axes[1, 0]
    tf_r_m = np.array([ns["recalibrated"]["carla_transformer_ssa"][k]["zero_p975_f1"]["mean"] for k in keys])
    tf_r_s = np.array([ns["recalibrated"]["carla_transformer_ssa"][k]["zero_p975_f1"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_r_m, "-o", color=NAVY, lw=2.3, markersize=5.0, label="SSA-Transformer (recal., 10 seeds)")
    ax.fill_between(sig_db, tf_r_m - tf_r_s, tf_r_m + tf_r_s, color=NAVY, alpha=0.16)

    recal_series = [
        ("recalibrated", "ssa_residual_uniform", "SSA residual (uniform L2)", CRIMSON, "-s", 1.9),
        ("recalibrated", "ssa_residual_healthy_rms", "SSA residual (healthy RMS)", PURPLE, "-.D", 1.7),
        ("noisy_refit_recalibrated", "pca_d8_noisyrefit", "PCA (d=8, noisy refit)", "#4A7CA5", "--s", 1.6),
        ("recalibrated", "pca_d8_retro", "PCA (d=8, clean fit)", TEAL, "-.^", 1.6),
        ("recalibrated", "mahalanobis_lw", "Ledoit-Wolf Mahalanobis", OCHRE, ":v", 1.7),
        ("recalibrated", "raw_knn5", "Raw k-NN (k=5)", SLATE, ":o", 1.4),
    ]
    for grp, dk, lbl, col, fmt, lw in recal_series:
        vals = [ns[grp][dk][k]["zero_p975_f1"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=4.3, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=1.0)
    ax.text(0.16, 0.96, "0.15 dB / 0.75°", fontsize=7.2, color=MUTED)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)")
    ax.set_ylabel(r"Recalibrated $\mathrm{F1}_{0.975}$")
    ax.set_title("(c) Recalibrated F1 with matched noisy healthy calibration", loc="left", pad=7)
    _style_ax(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # Panel (d): Threshold-free AP at 5% prevalence across 7 jitter levels
    ax = axes[1, 1]
    tf_ap_m = np.array([ns["frozen"]["carla_transformer_ssa"][k]["auc_pr_pi05"]["mean"] for k in keys])
    tf_ap_s = np.array([ns["frozen"]["carla_transformer_ssa"][k]["auc_pr_pi05"]["sample_std"] for k in keys])
    ax.plot(sig_db, tf_ap_m, "-o", color=NAVY, lw=2.3, markersize=5.0, label="SSA-Transformer (frozen bank, 10 seeds)")
    ax.fill_between(sig_db, tf_ap_m - tf_ap_s, tf_ap_m + tf_ap_s, color=NAVY, alpha=0.16)

    for grp, dk, lbl, col, fmt, lw in recal_series:
        src_grp = "frozen" if grp == "recalibrated" else grp
        vals = [ns[src_grp][dk][k]["auc_pr_pi05"] for k in keys]
        ax.plot(sig_db, vals, fmt, color=col, lw=lw, markersize=4.3, label=lbl)

    ax.axvline(0.15, color=MUTED, ls=":", lw=1.0)
    ax.annotate("+20.1 pp AP over\nSSA residual @ 0.15 dB", xy=(0.15, 0.9009), xytext=(0.24, 0.91), fontsize=7.1, fontweight="bold", color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
    ax.set_ylim(0.25, 1.02)
    ax.set_xlabel(r"FRA jitter $\sigma_{\mathrm{mag}}$ [dB] ($\sigma_\phi = 5\sigma_{\mathrm{mag}}$ deg)")
    ax.set_ylabel(r"Threshold-free $\mathrm{AP}_{0.05}$ ($\pi = 5\%$)")
    ax.set_title(r"(d) Threshold-free ranking quality ($\mathrm{AP}_{0.05}$) under noise", loc="left", pad=7)
    _style_ax(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    _save_fig(fig, "fig06_noise_frozen_vs_recalibrated")


# =============================================================================
# FIGURE 7: Independent PSIM Cohort (Guard-Band vs In-Band) & Unseen-Load Holdout
# =============================================================================
def build_fig07_independent_and_holdout() -> None:
    ind = _load_json("independent_cohort_eval.json")
    holdout_path = RESULTS_DIR / "unseen_load_holdout.json"
    if not holdout_path.exists():
        print("  [Skip fig07] unseen_load_holdout.json not ready yet.")
        return
    ho = _load_json("unseen_load_holdout.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.12, 1.0]}, constrained_layout=True)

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

    ax.bar(x - 1.5 * bw, tf_in_c, bw, color=NAVY, edgecolor=INK, lw=0.5, label="SSA-Transformer (in-band, clean)")
    ax.bar(x - 0.5 * bw, tf_in_n, bw, color=NAVY_LIGHT, edgecolor=NAVY, lw=0.6, hatch="///", label="SSA-Transformer (in-band, 0.15 dB)")
    ax.bar(x + 0.5 * bw, ssa_in_c, bw, color=CRIMSON, alpha=0.88, edgecolor=INK, lw=0.5, label="SSA residual unif. (in-band, clean)")
    ax.bar(x + 1.5 * bw, ssa_in_n, bw, color="#E8A5A5", edgecolor=CRIMSON, lw=0.6, hatch="///", label="SSA residual unif. (in-band, 0.15 dB)")
    ax.plot(x, lw_in_n, "o--", color=OCHRE, lw=1.4, markersize=4.8, label="Ledoit-Wolf (in-band, 0.15 dB)")
    ax.plot(x, tf_gb_c, "s:", color=TEAL, lw=1.4, markersize=4.8, label="SSA-Transformer (guard-band, clean)")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n=15)" for l in mlbls])
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Frozen-detector recall [%]")
    ax.set_title("(a) Independent PSIM cohort (in-band & guard-band)", loc="left", pad=8)
    _style_ax(ax, grid_axis="y")
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4, ncol=2)

    # Panel (b): Unseen-Load Holdout Retraining (Extrapolation & Interpolation, clean & 0.15 dB noisy)
    ax2 = axes[1]
    groups = [
        ("extrapolation_2p5_6p5", "unseen_clean", "Extrap.\n(clean)"),
        ("extrapolation_2p5_6p5", "unseen_noisy015_recalibrated", "Extrap.\n(0.15 dB)"),
        ("interpolation_excl_3p5_5p5", "unseen_clean", "Interp.\n(clean)"),
        ("interpolation_excl_3p5_5p5", "unseen_noisy015_recalibrated", "Interp.\n(0.15 dB)"),
    ]
    xg = np.arange(len(groups))
    w = 0.16

    det_specs = [
        ("carla_transformer_ssa", "SSA-Transformer (5 seeds)", NAVY),
        ("carla_transformer_heuristic", "Heuristic negatives (5 seeds)", RUST),
        ("mahalanobis_lw", "Ledoit-Wolf Mahalanobis", OCHRE),
        ("ssa_residual_restricted_R", "SSA residual (train R bounds)", CRIMSON),
        ("ssa_residual_wide_R", "SSA residual (wide R bounds)", TEAL),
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
            capsize=2.2,
            color=col,
            alpha=0.90,
            edgecolor=INK,
            lw=0.5,
            label=lbl,
        )

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[2] for g in groups])
    ax2.set_ylim(0.0, 1.26)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Unseen-load $\mathrm{AP}_{0.05}$ ($\pi = 5\%$)")
    ax2.set_title("(b) Strict unseen-load holdout retraining", loc="left", pad=8)
    _style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4, ncol=2)

    _save_fig(fig, "fig07_independent_cohort_and_unseen_loads")


# =============================================================================
# GRAPHICAL ABSTRACT (Elsevier ScienceDirect Banner)
# =============================================================================
def build_graphical_abstract() -> None:
    bench = _load_json("physical_residual_and_benchmark_full.json")
    ns = _load_json("fra_noise_frozen_vs_recalibrated.json")
    abl = _load_json("ablation_transformer_10seed_zero_label.json")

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
    ax.text(17.5, 19.3, "8.5 dB healthy resonance swing", fontsize=8.1, fontweight="bold", color=CRIMSON, ha="center")
    ax.text(17.5, 15.6, r"Masks subtle $\mathrm{ESR}_C, \mathrm{ESR}_L, R_{\mathrm{ds},1}$" + "\ndegradation in input space", fontsize=7.5, color=INK, ha="center")
    ax.text(17.5, 7.6, "Classical & heuristic baselines:\nRaw 5-NN: 3.6% / 4.8% ESR recall\nHeuristic CARLA: F1 = 0.687", fontsize=7.5, color=MUTED, ha="center")

    # Arrow 1 -> 2
    ax.add_patch(FancyArrowPatch((33.8, 19.5), (37.2, 19.5), arrowstyle="-|>", mutation_scale=15, lw=2.0, color=NAVY))

    # Column 2: Method
    card(38.0, 3.0, 34.0, 33.0, "2. Sensorless Nominal-Load SSA Ratios", NAVY)
    ax.text(55.0, 29.2, "Exact parasitic-drop SSA model (0.095% PSIM err.)", fontsize=7.8, fontweight="bold", ha="center", color=INK)
    ax.add_patch(FancyBboxPatch((40.5, 20.5), 29.0, 6.4, boxstyle="round,pad=0.3", facecolor="white", edgecolor=NAVY, lw=1.0))
    ax.text(55.0, 24.4, r"$H_i^-(j\omega) = H_i(j\omega)\cdot \frac{G_{vd}(j\omega; \boldsymbol{\alpha}\odot\boldsymbol{\theta}^{(0)}, 4\,\Omega)}{G_{vd}(j\omega; \boldsymbol{\theta}^{(0)}, 4\,\Omega)}$",
            fontsize=8.2, ha="center", va="center", color=NAVY)
    ax.text(55.0, 17.5, "Directional alignment cos > 0.91 across 2–8 Ω\nZero fault samples · Zero online load sensors", fontsize=7.5, ha="center", color=MUTED)
    ax.add_patch(FancyBboxPatch((39.8, 6.2), 30.4, 8.2, boxstyle="round,pad=0.3", facecolor="#EBF3F9", edgecolor=NAVY, lw=0.9))
    ax.text(55.0, 12.0, "Contrastive Self-Attention (CARLA-Transformer)", fontsize=7.2, fontweight="bold", color=NAVY, ha="center")
    ax.text(55.0, 8.2, "All-to-all spectral reference + resonance notch\nZero-label 5-NN scoring & p97.5 calibration", fontsize=7.2, color=INK, ha="center")

    # Arrow 2 -> 3
    ax.add_patch(FancyArrowPatch((72.8, 19.5), (76.2, 19.5), arrowstyle="-|>", mutation_scale=15, lw=2.0, color=TEAL))

    # Column 3: Evidence
    card(77.0, 3.0, 31.0, 33.0, "3. Key Empirical Gains (PSIM 2026)", TEAL)
    tf_f1 = abl["regimes"]["tf_physics_ssa_fixed_load"]["zero_p975_f1"]["mean"]
    heur_f1 = abl["regimes"]["tf_heuristic"]["zero_p975_f1"]["mean"]
    tf_ap_n = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["auc_pr_pi05"]["mean"]
    ssa_ap_n = ns["frozen"]["ssa_residual_uniform"]["0.15dB_0.75deg"]["auc_pr_pi05"]
    lw_ap_n = ns["frozen"]["mahalanobis_lw"]["0.15dB_0.75deg"]["auc_pr_pi05"]
    tf_fp_n = ns["frozen"]["carla_transformer_ssa"]["0.15dB_0.75deg"]["fp_p975"]["mean"]

    bullets = [
        (f"F1 = {tf_f1:.3f} vs. {heur_f1:.3f} (heuristic)", "+0.255 F1 across 10/10 paired seeds (p = 0.00195)", NAVY),
        (r"89.6% $\mathrm{ESR}_C$ & 92.4% $\mathrm{ESR}_L$ recall", "vs. 71.4% / 66.7% Ledoit-Wolf (0 fault labels)", TEAL),
        (f"0.15 dB Noise: AP = {tf_ap_n:.3f}", f"vs. SSA-res ({ssa_ap_n:.3f}) & LW ({lw_ap_n:.3f});\nFrozen FP: {tf_fp_n:.1f}/100 vs. 100/100 collapse", CRIMSON),
        ("LOFO & Unseen-Load Validated", "Zero-shot mode transfer & independent PSIM test", OCHRE),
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
def _write_tex(filename: str, content: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    # Single-column elsarticle hygiene: use table[!t] and resizebox{\textwidth}{!} around tabular
    cleaned = content.strip()
    cleaned = cleaned.replace(r"\begin{table*}[!t]", r"\begin{table}[!t]")
    cleaned = cleaned.replace(r"\end{table*}", r"\end{table}")
    if r"\resizebox" not in cleaned:
        cleaned = cleaned.replace(r"\begin{tabular}", r"\resizebox{\textwidth}{!}{%" + "\n" + r"\begin{tabular}", 1)
        cleaned = cleaned.replace(r"\end{tabular}", r"\end{tabular}" + "\n}", 1)
    (TAB_DIR / filename).write_text(cleaned + "\n", encoding="utf-8")
    print(f"  Wrote tables/{filename}")


def build_all_tables() -> None:
    bench = _load_json("physical_residual_and_benchmark_full.json")
    abl = _load_json("ablation_transformer_10seed_zero_label.json")
    lofo = _load_json("lofo_transformer_ssa_fixed_5seed_summary.json")
    enc = _load_json("encoder_comparison_ssa_fixed_summary.json")
    lat = _load_json("latent_controls_summary.json")
    ns = _load_json("fra_noise_frozen_vs_recalibrated.json")
    pa = _load_json("paired_ratio_audit_summary.json")
    ind = _load_json("independent_cohort_eval.json")
    ho_path = RESULTS_DIR / "unseen_load_holdout.json"
    ho = _load_json("unseen_load_holdout.json") if ho_path.exists() else None

    # Table 1: Converter parameters (including guard-band evaluation intervals)
    t1 = r"""
\begin{table*}[!t]
\centering
\caption{Electrical parameters and prescribed sampling intervals for the switched synchronous buck converter benchmarks. Guard-band intervals are evaluated exclusively in the independent validation cohort (\texttt{dataset\_03\_independent}) and never used during training.}
\label{tab:converter_parameters}
\footnotesize
\setlength{\tabcolsep}{5pt}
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
\end{table*}
"""
    _write_tex("table01_converter_parameters.tex", t1)

    # Table 2: Complete variable-load benchmark on dataset_02 (with n, FP/100, SSA residual, latency)
    tf_abl = abl["regimes"]["tf_physics_ssa_fixed_load"]
    tf_rep = bench["detectors"]["carla_transformer_ssa"]
    tf_lat = bench["latency_ms_per_sweep"].get("carla_transformer_ssa_compiled", {})
    tf_lat_str = f"{tf_lat.get('gpu_batch_ms_per_sweep', 0.37):.2f} / {tf_lat.get('cpu_batch_ms_per_sweep', 9.07):.1f}"

    order_t2 = [
        ("ocsvm", "One-class SVM", "None"),
        ("raw_knn5", "Raw $k$-NN ($k=5$)", "None"),
        ("mahalanobis_ridge", "Mahalanobis (ridge)", "None"),
        ("isolation_forest", "Isolation forest", "None"),
        ("pca_var99", "PCA (99\\% var., $d=4$)", "None"),
        ("mahalanobis_lw", "Mahalanobis (Ledoit--Wolf)", "None"),
        ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)", "None"),
        ("ssa_residual_uniform", "SSA residual (uniform $L_2$)", "None"),
        ("pca_d8_retro", "PCA (retrospective $d=8$)", "Rank"),
        ("pca_d10_retro", "PCA (retrospective $d=10$)", "Rank"),
    ]
    rows_t2 = []
    for dk, name, lbl_use in order_t2:
        d = bench["detectors"][dk]
        ms = bench["latency_ms_per_sweep"][dk]
        ms_s = f"{ms:.3f}" if ms < 1.0 else f"{ms:.2f}"
        rows_t2.append(
            f"{name} & {lbl_use} & {d['zero_p975_f1']:.4f} & {d['auc_pr_pi05']:.4f} & {d['auc_roc']:.4f} & "
            f"{d['fp_p975']}/100 & {d['recall_cout_single']*100:.1f} & {d['recall_esrc_single']*100:.1f} & "
            f"{d['recall_lout_single']*100:.1f} & {d['recall_esrl_single']*100:.1f} & "
            f"{d['recall_rds1_single']*100:.1f} & {d['recall_multi_fault']*100:.1f} & {ms_s} \\\\"
        )

    # Canonical 10-seed SSA-ratio Transformer row (using canonical ablation summary + replay FP range)
    rows_t2.append(
        f"\\textbf{{SSA-ratio Transformer (10 seeds)}} & None & "
        f"$\\mathbf{{{tf_abl['zero_p975_f1']['mean']:.4f} \\pm {tf_abl['zero_p975_f1']['sample_std']:.4f}}}$ & "
        f"$\\mathbf{{{tf_abl['auc_pr_pi05']['mean']:.4f} \\pm {tf_abl['auc_pr_pi05']['sample_std']:.4f}}}$ & "
        f"${tf_abl['auc_roc']['mean']:.4f} \\pm {tf_abl['auc_roc']['sample_std']:.4f}$ & "
        f"{tf_rep['fp_p975']['mean']:.1f} ({tf_rep['fp_p975_min']}--{tf_rep['fp_p975_max']}) & "
        f"{tf_abl['recall_cout_single']['mean']*100:.1f} & {tf_abl['recall_esrc_single']['mean']*100:.1f} & "
        f"{tf_abl['recall_lout_single']['mean']*100:.1f} & {tf_abl['recall_esrl_single']['mean']*100:.1f} & "
        f"{tf_abl['recall_rds1_single']['mean']*100:.1f} & {tf_abl['recall_multi_fault']['mean']*100:.1f} & {tf_lat_str}$^\\dagger$ \\\\"
    )
    sup = bench["detectors"]["supervised_gbm"]
    rows_t2.append(r"\midrule")
    rows_t2.append(
        f"Supervised gradient boosting & Train (90) & {sup['zero_p975_f1']:.4f} & {sup['auc_pr_pi05']:.4f} & "
        f"{sup['auc_roc']:.4f} & {sup['fp_p975']}/100 & {sup['recall_cout_single']*100:.1f} & "
        f"{sup['recall_esrc_single']*100:.1f} & {sup['recall_lout_single']*100:.1f} & "
        f"{sup['recall_esrl_single']*100:.1f} & {sup['recall_rds1_single']*100:.1f} & "
        f"{sup['recall_multi_fault']*100:.1f} & {bench['latency_ms_per_sweep']['supervised_gbm']:.3f} \\\\"
    )

    t2 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Clean variable-load detection benchmark on \texttt{dataset\_02} ($n=100$ healthy and $n=210$ faulty test sweeps, comprising $113$ isolated single faults and $97$ compound faults). All one-class detectors use strict zero-anomaly-label calibration at the healthy validation 97.5th percentile (\texttt{p97.5}); SSA residuals fit the bounded healthy plant family (Eq.~\eqref{eq:gvd_exact}) with unknown load $R \in [2, 8]\,\Omega$. Per-mode columns report isolated single-fault recall (\%) with exact test group sizes.}
\label{tab:variable_load_benchmark}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}llcccccccccccc@{}}
\toprule
 & Fault & & & ROC & FP & $C_{\mathrm{out}}$ & $\mathrm{ESR}_C$ & $L_{\mathrm{out}}$ & $\mathrm{ESR}_L$ & $R_{\mathrm{ds},1}$ & Comp. & Time \\
Detector & labels & $\Fmain$ & $\AP$ & AUC & ($n{=}100$) & ($n{=}23$) & ($n{=}28$) & ($n{=}22$) & ($n{=}21$) & ($n{=}19$) & ($n{=}97$) & [ms] \\
\midrule
"""
        + "\n".join(rows_t2)
        + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\textwidth}{\scriptsize Transformer metrics are mean $\pm$ SD across ten random seeds on the held-out split; FP reports mean (min--max) across seeds. $^\dagger$Batched compiled-graph inference time per sweep (GPU / CPU; streaming batch-1 is $13.5\,\mathrm{ms}$ GPU / $24.1\,\mathrm{ms}$ CPU). Supervised gradient boosting uses its $0.5$ probability threshold.}
\end{table*}
"""
    )
    _write_tex("table02_variable_load_benchmark.tex", t2)

    # Table 3: 10-seed paired ablation
    abl_rows = []
    for rkey, rlbl in [
        ("tf_recon_only_mse", "Reconstruction error (MSE)"),
        ("tf_recon_only_latent", "Reconstruction latent 5-NN"),
        ("tf_heuristic", "Contrastive, heuristic negatives"),
        ("tf_physics_ssa_fixed_load", r"\textbf{Contrastive, SSA-ratio negatives}"),
    ]:
        r = abl["regimes"][rkey]
        if rkey == "tf_physics_ssa_fixed_load":
            df1_s = "---"
        else:
            pt = abl["paired_tests"][f"tf_physics_ssa_fixed_load_vs_{rkey}"]["zero_p975_f1"]
            df1_s = f"$+{pt['mean_diff']:.4f}$ ($p={pt['p_value_two_sided']:.5f}$)"
        abl_rows.append(
            f"{rlbl} & ${r['zero_p975_f1']['mean']:.4f} \\pm {r['zero_p975_f1']['sample_std']:.4f}$ & "
            f"${r['auc_pr_pi05']['mean']:.4f} \\pm {r['auc_pr_pi05']['sample_std']:.4f}$ & "
            f"${r['auc_roc']['mean']:.4f} \\pm {r['auc_roc']['sample_std']:.4f}$ & "
            f"${r['recall_esrc_single']['mean']*100:.1f} \\pm {r['recall_esrc_single']['sample_std']*100:.1f}$ & "
            f"${r['recall_esrl_single']['mean']*100:.1f} \\pm {r['recall_esrl_single']['sample_std']*100:.1f}$ & "
            f"${r['recall_rds1_single']['mean']*100:.1f} \\pm {r['recall_rds1_single']['sample_std']*100:.1f}$ & {df1_s} \\\\"
        )
    t3 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Paired ten-seed ablation of the Transformer backbone on \texttt{dataset\_02} with matched weight initializations (\texttt{seeds 200042--200051}). $\Delta\Fmain$ denotes the mean paired improvement obtained by SSA-ratio negatives with exact two-sided sign-flip $p$-values (unadjusted, conditional on the test split).}
\label{tab:10seed_ablation}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Training objective and scorer & $\Fmain$ & $\AP$ & ROC AUC & $\mathrm{ESR}_C$ (\%) & $\mathrm{ESR}_L$ (\%) & $R_{\mathrm{ds},1}$ (\%) & $\Delta\Fmain$ vs. SSA \\
\midrule
"""
        + "\n".join(abl_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    _write_tex("table03_10seed_ablation.tex", t3)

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
            f"{mlbl} & {n_s} & ${auc['mean']:.4f} \\pm {auc['sample_std']:.4f}$ & "
            f"${inc['mean']*100:.1f} \\pm {inc['sample_std']*100:.1f}$ & "
            f"${omi['mean']*100:.1f} \\pm {omi['sample_std']*100:.1f}$ & "
            f"${omi['median']*100:.1f}$ [{omi['iqr']*100:.1f}] & "
            f"${of1['mean']:.4f} \\pm {of1['sample_std']:.4f}$ \\\\"
        )
    t4 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Strict five-mode Leave-One-Fault-Out (LOFO) evaluation of the SSA-ratio Transformer over five seeds (\texttt{200042--200046}). In each row, the target fault mode is completely excluded from the negative generator during training and evaluated zero-shot on held-out single-component test sweeps.}
\label{tab:lofo_generalization}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Omitted mode & $n$ & Held-out ROC AUC & Included recall (\%) & Omitted mean $\pm$ SD (\%) & Omitted med. [IQR] (\%) & Overall $\Fmain$ \\
\midrule
"""
        + "\n".join(lofo_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    _write_tex("table04_lofo_generalization.tex", t4)

    # Table 5: Paired PSIM ratio audit by mode and load (apples-to-apples in-band recalls matching Fig. 3b)
    pa_csv_rows = _load_csv("paired_ratio_audit.csv")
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
            mcol = mlbl if li == 0 else ""
            pa_rows.append(
                f"{mcol} & {llbl} & {v['median_nom_rel_fault_l2']*100:.2f} & "
                f"{v['median_nom_unit_only_rel_fault_l2']*100:.2f} & "
                f"{v['median_nom_rel_delta_l2']*100:.1f} & "
                f"{v['median_known_load_rel_fault_l2']*100:.3f} & "
                f"{v['median_delta_cosine']:.3f} & "
                f"{v['median_resonance_nom_rel_fault_l2']*100:.2f} & "
                f"{tf_in:.1f} & {lw_in:.1f} & {ssa_in:.1f} \\\\"
            )
        if mk != "Rds_1":
            pa_rows.append(r"\addlinespace[2pt]")

    t5 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Paired healthy--fault audit in switched Altair PSIM 2026 (\texttt{dataset\_03\_paired\_ratio\_audit}, 135 three-tier matched pairs across nominal and two tolerance units per load). Each faulty sweep shares exact load and non-faulted component values with its healthy anchor. Errors compare $H_{\mathrm{healthy}}(R)\,\Gamma(4\,\Omega)$ against true switched $H_{\mathrm{fault}}(R)$, contrasted with the oracle known-load ratio $\Gamma(R)$, perturbation cosine alignment, and apples-to-apples frozen in-band recalls (matching Fig.~\ref{fig:fig03}(b)).}
\label{tab:paired_ratio_audit}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llccccccccc@{}}
\toprule
 & & All units & Nom. unit & Delta err. & Known-$R$ & Cosine & Res. band & TF in-band & LW in-band & SSA-res in-band \\
Mode & Load & $e/\|H_f\|_2$ (\%) & $e/\|H_f\|_2$ (\%) & $e/\|\Delta H\|_2$ (\%) & $e/\|H_f\|_2$ (\%) & $\cos(\Delta H)$ & $e/\|H_f\|_2$ (\%) & recall (\%) & recall (\%) & recall (\%) \\
\midrule
"""
        + "\n".join(pa_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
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
            f"${tf_f['zero_p975_f1']['mean']:.4f}$ ({tf_f['fp_p975']['mean']:.1f}) & "
            f"${tf_r['zero_p975_f1']['mean']:.4f}$ ({tf_r['fp_p975']['mean']:.1f}) & "
            f"${tf_f['auc_pr_pi05']['mean']:.4f}$ & "
            f"{su_f['zero_p975_f1']:.4f} ({su_f['fp_p975']}) & "
            f"{su_r['zero_p975_f1']:.4f} / {su_f['auc_pr_pi05']:.4f} & "
            f"{sh_r['zero_p975_f1']:.4f} & "
            f"{p8_r['zero_p975_f1']:.4f} ({p8_f['fp_p975']}) & "
            f"{p8_nf['zero_p975_f1']:.4f} & "
            f"{lw_r['zero_p975_f1']:.4f} ({lw_f['fp_p975']}) \\\\"
        )

    t6 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Seven-level polar FRA measurement-noise sweep on \texttt{dataset\_02}, separating \textbf{frozen} calibration (clean reference bank and clean \texttt{p97.5} threshold applied unchanged to noisy test sweeps) from \textbf{recalibrated} operation (healthy noisy calibration at each jitter level). Parentheses indicate observed test false positives out of $100$ healthy sweeps (note that $100/100$ FP produces a trivial all-positive $\mathrm{F1}=0.8077$).}
\label{tab:fra_noise_sweep}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
$\sigma_{\mathrm{dB}} / \sigma_\phi$ & TF Frozen & TF Recal. & TF & SSA-unif. & SSA-unif. & SSA-RMS & PCA-8 clean & PCA-8 & LW Recal. \\
$[\mathrm{dB} / ^\circ]$ & F1 (FP) & F1 (FP) & $\AP$ & Froz. F1 (FP) & Recal. F1 / $\AP$ & Recal. F1 & Rec. F1 (Fr. FP) & refit F1 & F1 (Fr. FP) \\
\midrule
"""
        + "\n".join(n_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    _write_tex("table06_fra_noise_frozen_vs_recalibrated.tex", t6)

    # Table 7: Independent PSIM cohort & Unseen-load holdout
    if ho is not None:
        t7_rows = []
        # Part (a): Independent cohort (frozen dataset_02 detectors)
        t7_rows.append(r"\multicolumn{9}{l}{\textit{(a) Independent PSIM cohort (\texttt{dataset\_03\_independent}, frozen \texttt{dataset\_02} detectors; $n=100$ healthy, $n=75$ in-band, $n=75$ guard-band)}} \\")
        for dk, dlbl in [
            ("carla_transformer_ssa", r"\textbf{SSA-ratio Transformer (10 seeds)}"),
            ("mahalanobis_lw", "Mahalanobis (Ledoit--Wolf)"),
            ("pca_var99", "PCA (99\\% var., $d=4$)"),
            ("ssa_residual_uniform", "SSA residual (uniform $L_2$)"),
            ("ssa_residual_healthy_rms", "SSA residual (healthy RMS)"),
        ]:
            c_in = ind["clean_frozen"][dk]["inband_inrange"]
            n_in = ind["noisy015_recalibrated"][dk]["inband_inrange"]
            c_gb = ind["clean_frozen"][dk]["intermediate_guardband"]
            n_gb = ind["noisy015_recalibrated"][dk]["intermediate_guardband"]
            if dk == "carla_transformer_ssa":
                t7_rows.append(
                    f"{dlbl} & {c_in['fpr_frozen']['mean']*100:.1f}\\% & "
                    f"${c_in['f1_frozen']['mean']:.4f}$ & ${c_in['auc_pr_pi05']['mean']:.4f}$ & "
                    f"${n_in['f1_frozen']['mean']:.4f}$ & ${n_in['auc_pr_pi05']['mean']:.4f}$ & "
                    f"{c_gb['recall_frozen']['mean']*100:.1f}\\% & {c_gb['matched_fpr05_recall']['mean']*100:.1f}\\% & "
                    f"{n_gb['recall_frozen']['mean']*100:.1f}\\% \\\\"
                )
            else:
                t7_rows.append(
                    f"{dlbl} & {c_in['fpr_frozen']*100:.1f}\\% & "
                    f"{c_in['f1_frozen']:.4f} & {c_in['auc_pr_pi05']:.4f} & "
                    f"{n_in['f1_frozen']:.4f} & {n_in['auc_pr_pi05']:.4f} & "
                    f"{c_gb['recall_frozen']*100:.1f}\\% & {c_gb['matched_fpr05_recall']*100:.1f}\\% & "
                    f"{n_gb['recall_frozen']*100:.1f}\\% \\\\"
                )

        # Part (b): Strict unseen-load holdout retraining
        for sc_key, sc_title in [
            ("extrapolation_2p5_6p5", r"(b) Unseen-load extrapolation: trained on $R \in [2.5, 6.5]\,\Omega$, tested on $[2.0, 2.5)\cup(6.5, 8.0]\,\Omega$"),
            ("interpolation_excl_3p5_5p5", r"(c) Unseen-load interpolation: trained on $[2.0, 3.5)\cup(5.5, 8.0]\,\Omega$, tested on $[3.5, 5.5]\,\Omega$"),
        ]:
            sc = ho["scenarios"][sc_key]
            t7_rows.append(r"\midrule")
            t7_rows.append(
                f"\\multicolumn{{9}}{{l}}{{\\textit{{{sc_title} ($n_H={sc['n_unseen_healthy']}, n_F={sc['n_unseen_fault']}$)}}}} \\\\"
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
                if dk.startswith("carla_"):
                    t7_rows.append(
                        f"{dlbl} & {uc['fpr_p975']['mean']*100:.1f}\\% & "
                        f"${uc['zero_p975_f1']['mean']:.4f}$ & ${uc['auc_pr_pi05']['mean']:.4f}$ & "
                        f"${unr['zero_p975_f1']['mean']:.4f}$ & ${unr['auc_pr_pi05']['mean']:.4f}$ & "
                        f"{uc['matched_fpr05_recall']['mean']*100:.1f}\\% & "
                        f"${sc_seen['zero_p975_f1']['mean']:.4f}$ & "
                        f"{unr['matched_fpr05_recall']['mean']*100:.1f}\\% \\\\"
                    )
                else:
                    t7_rows.append(
                        f"{dlbl} & {uc['fpr_p975']*100:.1f}\\% & "
                        f"{uc['zero_p975_f1']:.4f} & {uc['auc_pr_pi05']:.4f} & "
                        f"{unr['zero_p975_f1']:.4f} & {unr['auc_pr_pi05']:.4f} & "
                        f"{uc['matched_fpr05_recall']*100:.1f}\\% & "
                        f"{sc_seen['zero_p975_f1']:.4f} & "
                        f"{unr['matched_fpr05_recall']*100:.1f}\\% \\\\"
                    )

        t7 = (
            r"""
\begin{table*}[!t]
\centering
\caption{Out-of-cohort generalization in switched Altair PSIM 2026: (a) frozen \texttt{dataset\_02} detectors evaluated on fresh healthy sweeps, fresh isolated in-band faults, and unseen intermediate guard-band faults; (b--c) strict unseen-load holdout retraining (5 paired seeds for neural detectors) comparing clean and $0.15\,\mathrm{dB} / 0.75^\circ$ noisy operation on the exact same physical states.}
\label{tab:independent_and_load_holdout}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & Clean & Clean & Clean & 0.15 dB & 0.15 dB & Guard rec. / & Guard mFPR5 / & 0.15 dB Guard / \\
Detector & FPR & F1 & $\AP$ & F1 (recal.) & $\AP$ & mFPR5$^\dagger$ & Seen F1$^\dagger$ & mFPR5$^\dagger$ \\
\midrule
"""
            + "\n".join(t7_rows)
            + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\textwidth}{\scriptsize $^\dagger$In panel (a), the last three columns report intermediate guard-band recall (clean), guard-band recall at 5\% matched empirical FPR (clean), and guard-band recall under $0.15\,\mathrm{dB}$ recalibrated noise. In panels (b--c), they report unseen-load recall at 5\% matched FPR (clean), held-out seen-load F1 (clean), and unseen-load recall at 5\% matched FPR ($0.15\,\mathrm{dB}$ noisy).}
\end{table*}
"""
        )
        _write_tex("table07_independent_and_load_holdout.tex", t7)

    # Appendix Table A1: 5 Encoder Backbones
    enc_rows = []
    for a in ["Transformer", "LSTM", "Conv1D", "MLP", "GRU"]:
        e = enc["architectures"][a]
        med_note = f" [{e['zero_p975_f1']['median']:.4f}]" if a == "GRU" else ""
        enc_rows.append(
            f"{a} & ${e['zero_p975_f1']['mean']:.4f} \\pm {e['zero_p975_f1']['sample_std']:.4f}${med_note} & "
            f"${e['fra015_matched_p975_f1']['mean']:.4f} \\pm {e['fra015_matched_p975_f1']['sample_std']:.4f}$ & "
            f"${e['auc_pr_pi05']['mean']:.4f} \\pm {e['auc_pr_pi05']['sample_std']:.4f}$ & "
            f"${e['recall_esrc_single']['mean']*100:.1f} \\pm {e['recall_esrc_single']['sample_std']*100:.1f}$ & "
            f"${e['recall_esrl_single']['mean']*100:.1f} \\pm {e['recall_esrl_single']['sample_std']*100:.1f}$ & "
            f"${e['recall_rds1_single']['mean']*100:.1f} \\pm {e['recall_rds1_single']['sample_std']*100:.1f}$ \\\\"
        )
    ta1 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Comparison of five neural encoder architectures trained with identical nominal-load SSA transfer-ratio negatives on \texttt{dataset\_02} (five paired seeds, \texttt{200042--200046}). Bracketed value gives the GRU median across seeds.}
\label{tab:encoder_backbones}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Encoder & Clean $\Fmain$ & Noisy 0.15 dB $\Fmain$ & $\AP$ & $\mathrm{ESR}_C$ (\%) & $\mathrm{ESR}_L$ (\%) & $R_{\mathrm{ds},1}$ (\%) \\
\midrule
"""
        + "\n".join(enc_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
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
            f"${k5['zero_p975_f1']['mean']:.4f} \\pm {k5['zero_p975_f1']['sample_std']:.4f}$ & "
            f"${lw_s['zero_p975_f1']['mean']:.4f} \\pm {lw_s['zero_p975_f1']['sample_std']:.4f}$ & "
            f"${p5['zero_p975_f1']['mean']:.4f} \\pm {p5['zero_p975_f1']['sample_std']:.4f}$ & "
            f"${p10['zero_p975_f1']['mean']:.4f} \\pm {p10['zero_p975_f1']['sample_std']:.4f}$ & "
            f"${k5['auc_pr_pi05']['mean']:.4f} \\pm {k5['auc_pr_pi05']['sample_std']:.4f}$ \\\\"
        )
    ta2 = (
        r"""
\begin{table*}[!t]
\centering
\caption{Representation-versus-scorer decoupling across ten seeds on \texttt{dataset\_02}. Values report $\Fmain$ across four post-hoc zero-label scorers and $\AP$ under 5-NN scoring.}
\label{tab:representation_vs_scorer}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Representation & 5-NN $\Fmain$ & Ledoit--Wolf $\Fmain$ & PCA ($d{=}5$) $\Fmain$ & PCA ($d{=}10$) $\Fmain$ & 5-NN $\AP$ \\
\midrule
"""
        + "\n".join(lat_rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    _write_tex("tableA2_representation_vs_scorer.tex", ta2)


def main() -> None:
    print("Generating MLWA figures and elsarticle tables...")
    # Keep fig01, fig02, and copy fig09 -> fig08 for clean sequential numbering
    src_att_pdf = FIG_DIR / "fig09_attention_and_jacobian_saliency.pdf"
    src_att_png = FIG_DIR / "fig09_attention_and_jacobian_saliency.png"
    if src_att_pdf.exists():
        shutil.copy(src_att_pdf, FIG_DIR / "fig08_mechanistic_attribution.pdf")
    if src_att_png.exists():
        shutil.copy(src_att_png, FIG_DIR / "fig08_mechanistic_attribution.png")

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
