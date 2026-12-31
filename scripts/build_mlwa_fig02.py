#!/usr/bin/env python3
"""Build the manuscript fig02 (physics SSA fidelity and Bode) with CM fonts.

Draws the figure directly in the look of the other MLWA figures: importing
``generate_mlwa_submission_artifacts`` applies its Computer Modern rcParams and
provides its palette, axis styling, JSON loader and saver. Writes
``$MLWA_PAPER_DIR/figures/fig02_physics_ssa_fidelity_and_bode.{pdf,png}``.

Panels: (a) variable-load Bode magnitude over phase, (b) nominal-load SSA fault
ratios magnitude over phase, (c) median and 95th-percentile relative L2 error
against PSIM (horizontal bars spanning both rows).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing the generator applies its Computer Modern rcParams at module load.
from scripts.generate_mlwa_submission_artifacts import (  # noqa: E402
    CRIMSON,
    INK,
    MUTED,
    NAVY,
    NAVY_LIGHT,
    OCHRE,
    PURPLE,
    SLATE,
    TEAL,
    _err,
    _load_json,
    _pct,
    _save_fig,
    _style_ax,
)
from src.data.physics_anomaly import BuckConverter  # noqa: E402


def _ratio_curves(freqs_hz: np.ndarray) -> list[tuple[str, np.ndarray, str, str]]:
    """Return (label, complex ratio Gamma, colour, linestyle) for the five fault factors."""
    omega = 2.0 * np.pi * freqs_hz
    base = BuckConverter(
        vin=50.0,
        duty=0.40,
        inductance=200e-6,
        capacitance=100e-6,
        load=4.0,
        esr_ind=0.10,
        esr_cap=0.02,
        rds=0.01,
        rds_low=0.0,
    )
    h0 = base.transfer_function().frequency_response(omega)
    specs = [
        (r"$C_{\mathrm{out}}$ ($-35\%$)", {"capacitance": 0.65}, NAVY, "-"),
        (r"$L_{\mathrm{out}}$ ($-35\%$)", {"inductance": 0.65}, PURPLE, "--"),
        (r"$\mathrm{ESR}_C$ ($+150\%$)", {"esr_cap": 2.50}, TEAL, "-."),
        (r"$\mathrm{ESR}_L$ ($+150\%$)", {"esr_ind": 2.50}, OCHRE, "--"),
        (r"$R_{\mathrm{ds},1}$ ($+350\%$)", {"rds": 4.50}, CRIMSON, ":"),
    ]
    out = []
    for lbl, factors, col, ls in specs:
        ht = base.scaled(**factors).transfer_function().frequency_response(omega)
        out.append((lbl, ht / h0, col, ls))
    return out


def main() -> None:
    bode = _load_json("bode_plot_payload.json")
    audit_ds02 = _load_json("data_physics_audit.json")
    audit_ds01 = json.loads(
        (ROOT / "papers" / "results" / "mlwa_study" / "data_physics_audit.json").read_text(
            encoding="utf-8"
        )
    )

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.35],
        left=0.095,
        right=0.99,
        top=0.915,
        bottom=0.40,
        hspace=0.16,
        wspace=0.66,
    )
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phs = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_rm = fig.add_subplot(gs[0, 1])
    ax_rp = fig.add_subplot(gs[1, 1], sharex=ax_rm)
    ax_err = fig.add_subplot(gs[:, 2])

    band_col = NAVY_LIGHT
    f_khz = np.asarray(bode["frequencies_hz"], dtype=float) / 1000.0

    # ---- (a) variable-load Bode ----
    for ax in (ax_mag, ax_phs):
        ax.axvspan(0.7, 2.0, color="#fff3cd", alpha=0.55, zorder=0, lw=0)
    ax_mag.fill_between(
        f_khz,
        bode["healthy_mag_p025_db"],
        bode["healthy_mag_p975_db"],
        color=band_col,
        alpha=0.45,
        lw=0,
        label=r"Healthy 95% envelope ($R_{\mathrm{out}}\in[2,8]\,\Omega$)",
    )
    ax_mag.plot(f_khz, bode["healthy_mag_median_db"], color=NAVY, lw=1.6, label="Healthy median")
    ax_phs.fill_between(
        f_khz,
        bode["healthy_phase_p025_deg"],
        bode["healthy_phase_p975_deg"],
        color=band_col,
        alpha=0.45,
        lw=0,
    )
    ax_phs.plot(f_khz, bode["healthy_phase_median_deg"], color=NAVY, lw=1.6)
    for fkey, col, ls, lw in [("Esr_L", OCHRE, "--", 1.4), ("Rds_1", CRIMSON, ":", 1.7)]:
        ex = bode["fault_examples"][fkey]
        ax_mag.plot(f_khz, ex["mag_db"], color=col, ls=ls, lw=lw, label=ex["label"])
        ax_phs.plot(f_khz, ex["phase_deg"], color=col, ls=ls, lw=lw)

    for ax in (ax_mag, ax_phs):
        ax.set_xscale("log")
        _style_ax(ax)
    ax_mag.set_ylim(-52.0, 48.0)
    ax_mag.set_ylabel(r"$|G_{vd}(j\omega)|$ [dB]", fontsize=8)
    ax_mag.set_title("(a) Variable-load response", loc="left", fontsize=8.5, pad=4)
    ax_phs.set_ylabel(r"Phase $G_{vd}(j\omega)$ [deg]", fontsize=8)
    ax_phs.set_xlabel(r"Frequency $f$ [kHz]", fontsize=8)
    ax_phs.set_xlim(f_khz[0], f_khz[-1])
    plt.setp(ax_mag.get_xticklabels(), visible=False)
    ax_mag.tick_params(labelsize=7)
    ax_phs.tick_params(labelsize=7)
    h, l = ax_mag.get_legend_handles_labels()
    ax_phs.legend(
        h,
        l,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.36),
        ncol=1,
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        handlelength=1.6,
        labelspacing=0.3,
        borderpad=0.3,
    )

    # ---- (b) nominal-load SSA fault ratios ----
    freqs_hz = np.asarray(bode["frequencies_hz"], dtype=float)
    curves = _ratio_curves(freqs_hz)
    for ax in (ax_rm, ax_rp):
        ax.axhline(0.0, color="#666666", lw=0.8)
        ax.set_xscale("log")
        _style_ax(ax)
    for lbl, gamma, col, ls in curves:
        ax_rm.plot(f_khz, 20.0 * np.log10(np.abs(gamma)), color=col, ls=ls, lw=1.5, label=lbl)
        ax_rp.plot(f_khz, np.rad2deg(np.angle(gamma)), color=col, ls=ls, lw=1.5)
    ax_rm.set_ylim(-3.6, 8.0)
    ax_rm.set_ylabel(r"Ratio magnitude [dB]", fontsize=8)
    ax_rm.set_title("(b) Nominal-load fault ratios", loc="left", fontsize=8.5, pad=4)
    ax_rp.set_ylabel(r"Ratio phase [deg]", fontsize=8)
    ax_rp.set_xlabel(r"Frequency $f$ [kHz]", fontsize=8)
    plt.setp(ax_rm.get_xticklabels(), visible=False)
    ax_rm.tick_params(labelsize=7)
    ax_rp.tick_params(labelsize=7)
    h, l = ax_rm.get_legend_handles_labels()
    ax_rp.legend(
        h,
        l,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.36),
        ncol=2,
        fontsize=6.4,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
        handlelength=1.6,
        columnspacing=0.9,
        borderpad=0.3,
    )

    # ---- (c) relative L2 error against PSIM ----
    err2 = audit_ds02["psim_vs_analytic_rel_l2_error"]
    err1 = audit_ds01["psim_vs_analytic_rel_l2_error"]
    rows = [
        ("SSA at fixed 4 $\\Omega$", err2["ssa_ignoring_variable_rout_nominal_4ohm"], CRIMSON),
        ("Ideal static gain,\nvariable load", err2["legacy_lossless_with_true_rout"], OCHRE),
        ("SSA with losses,\nvariable load", err2["exact_ssa_with_true_rout"], NAVY),
        ("SSA with losses,\nfixed load", err1["exact_ssa_psim_body_diode_rds2_zero"], TEAL),
    ]
    y = np.arange(len(rows), dtype=float)
    meds = [r[1]["median_pct"] for r in rows]
    p95s = [r[1]["p95_pct"] for r in rows]
    ax_err.barh(y, meds, height=0.5, color=[r[2] for r in rows], edgecolor="white", zorder=3)
    ax_err.hlines(y, meds, p95s, color=INK, lw=1.4, zorder=4, label="95th percentile")
    ax_err.scatter(p95s, y, color=INK, s=18, zorder=5)
    for yi, med, p95, (_, _, col) in zip(y, meds, p95s, rows):
        txt = f"{_pct(med)}%" if med >= 1.0 else f"{_err(med)}%"
        ax_err.text(p95 * 1.25, yi, txt, va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)
    ax_err.set_xscale("log")
    ax_err.set_xlim(0.03, 400.0)
    ax_err.set_yticks(y)
    ax_err.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax_err.invert_yaxis()
    ax_err.set_xlabel("Median relative error (%)", fontsize=8)
    ax_err.set_title("(c) Error against PSIM", loc="left", fontsize=8.5, pad=4)
    ax_err.tick_params(labelsize=7)
    _style_ax(ax_err, grid_axis="x")
    ax_err.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D4D8",
    )

    _save_fig(fig, "fig02_physics_ssa_fidelity_and_bode")


if __name__ == "__main__":
    main()
