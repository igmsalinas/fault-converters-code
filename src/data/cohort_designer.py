"""Pure-NumPy experimental cohort designer for MLWA PSIM 2026 validation campaigns.

Zero TensorFlow / SciPy / Scikit-Learn dependencies so the exact same module runs
identically on the Linux training/test environment (``.venv``) and on the Windows
Altair PSIM 2026 host (``.venv_win``).

Designs two complementary switched-PSIM validation cohorts:
1. ``build_paired_ratio_audit_cohort``: exact matched healthy-fault pairs sharing
   identical operating load and identical non-faulted component tolerances,
   enabling direct measurement of the nominal-load SSA ratio discrepancy
   ``H_healthy(R) * Gamma(4 ohm) - H_fault(R)`` across load, mode, and severity.
2. ``build_independent_validation_cohort``: fresh out-of-cohort LHS sample with
   independent healthy sweeps, intermediate (guard-band / near-tolerance) faults,
   in-band single faults, and extended light-load CCM extrapolation sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

COMPONENTS_SIX: Tuple[str, ...] = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1", "Rout")
ACTIVE_FAULT_FIVE: Tuple[str, ...] = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1")

# Table 1 healthy multiplier bands (relative to nominal values in parameters.txt)
HEALTHY_MULTIPLIER_BANDS: Dict[str, Tuple[float, float]] = {
    "Cout": (0.80, 1.20),
    "Esr_C": (0.50, 2.00),
    "Lout": (0.80, 1.20),
    "Esr_L": (0.85, 1.40),
    "Rds_1": (1.00, 2.20),
    "Rout": (0.50, 2.00),
}

# Table 1 in-band fault multiplier intervals (relative to nominal)
INBAND_FAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "Cout": (0.30, 0.70),
    "Esr_C": (3.00, 8.00),
    "Lout": (0.40, 0.70),
    "Esr_L": (2.00, 6.00),
    "Rds_1": (3.00, 15.00),
}

# Strictly intermediate / guard-band intervals between healthy limits and Table 1 fault bounds
INTERMEDIATE_FAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "Cout": (0.70, 0.80),
    "Esr_C": (2.00, 3.00),
    "Lout": (0.70, 0.80),
    "Esr_L": (1.40, 2.00),
    "Rds_1": (2.20, 3.00),
}

# Three calibrated nominal-relative fault multipliers per mode for matched-pair audit:
# (intermediate/guard-band midpoint, moderate in-band, severe in-band)
PAIRED_AUDIT_SEVERITIES: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "Cout": (("intermediate", 0.75), ("moderate", 0.65), ("severe", 0.45)),
    "Esr_C": (("intermediate", 2.50), ("moderate", 3.50), ("severe", 6.00)),
    "Lout": (("intermediate", 0.75), ("moderate", 0.65), ("severe", 0.50)),
    "Esr_L": (("intermediate", 1.70), ("moderate", 2.50), ("severe", 4.50)),
    "Rds_1": (("intermediate", 2.60), ("moderate", 5.00), ("severe", 11.00)),
}


@dataclass(frozen=True)
class CohortSpec:
    """Metadata container for a planned PSIM simulation campaign."""

    name: str
    description: str
    seed: int
    n_simulations: int


def check_buck_ccm_margin(
    vin: float,
    duty: float,
    fsw: float,
    load_ohm: float,
    inductance_h: float,
) -> float:
    """Return ideal minimum inductor valley current (A); >0 indicates CCM."""
    vout = vin * duty
    iout = vout / load_ohm
    delta_il = vout * (1.0 - duty) / (inductance_h * fsw)
    return float(iout - 0.5 * delta_il)


def _lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.empty((0, d), dtype=np.float64)
    cut = np.arange(n, dtype=np.float64) / float(n)
    u = cut[:, None] + rng.random((n, d)) / float(n)
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


def _format_key(multipliers: Dict[str, float]) -> str:
    return "|".join(f"{c}={multipliers[c]:.6f}" for c in COMPONENTS_SIX)


def build_paired_ratio_audit_cohort(
    loads_ohm: Sequence[float] = (2.0, 4.0, 8.0),
    nominal_load_ohm: float = 4.0,
    n_random_anchors_per_load: int = 4,
    seed: int = 301,
) -> List[Dict[str, Any]]:
    """Build exact matched healthy-fault pairs at prescribed loads.

    At each load in ``loads_ohm``, creates:
    - 1 exact nominal anchor (all 5 component multipliers = 1.0)
    - ``n_random_anchors_per_load`` healthy tolerance units (shared across loads so
      load dependence is isolated cleanly)

    For every anchor and every active fault mode, spawns 3 paired faults sharing
    the exact same load and exact same 4 non-faulted component values, plus a
    reference ``Cout = 0.70`` point on the nominal unit at each load.
    """
    rng = np.random.default_rng(seed)

    # Sample shared healthy component backgrounds across the 5 components
    u_bg = _lhs(n_random_anchors_per_load, len(ACTIVE_FAULT_FIVE), rng)
    backgrounds: List[Tuple[str, Dict[str, float]]] = [
        ("nominal", {c: 1.0 for c in ACTIVE_FAULT_FIVE})
    ]
    for i in range(n_random_anchors_per_load):
        bg: Dict[str, float] = {}
        for j, comp in enumerate(ACTIVE_FAULT_FIVE):
            lo, hi = HEALTHY_MULTIPLIER_BANDS[comp]
            bg[comp] = round(float(lo + u_bg[i, j] * (hi - lo)), 6)
        backgrounds.append((f"unit{i + 1}", bg))

    rows: List[Dict[str, Any]] = []
    sim_idx = 0

    for load_ohm in loads_ohm:
        r_mult = round(float(load_ohm) / float(nominal_load_ohm), 6)
        load_tag = f"R{str(load_ohm).replace('.', 'p')}ohm"

        for unit_tag, bg in backgrounds:
            pair_group = f"{load_tag}_{unit_tag}"
            anc_mult = {**bg, "Rout": r_mult}
            rows.append(
                {
                    "filename": f"pair_{sim_idx:05d}.txt",
                    "set": "healthy",
                    "label": "normal",
                    "n_faults": 0,
                    "mode": "paired_audit",
                    "role": "anchor",
                    "pair_group": pair_group,
                    "unit_tag": unit_tag,
                    "load_ohm": float(load_ohm),
                    "fault_component": "none",
                    "severity_tier": "healthy",
                    "nominal_relative_multiplier": 1.0,
                    "anchor_relative_multiplier": 1.0,
                    "key": _format_key(anc_mult),
                    "multipliers": anc_mult,
                }
            )
            sim_idx += 1

            for comp in ACTIVE_FAULT_FIVE:
                for tier_name, nom_mult in PAIRED_AUDIT_SEVERITIES[comp]:
                    f_mult = dict(anc_mult)
                    f_mult[comp] = round(float(nom_mult), 6)
                    anc_rel = float(f_mult[comp]) / float(anc_mult[comp])
                    rows.append(
                        {
                            "filename": f"pair_{sim_idx:05d}.txt",
                            "set": "faulty",
                            "label": "anomalous",
                            "n_faults": 1,
                            "mode": "paired_audit",
                            "role": "paired_fault",
                            "pair_group": pair_group,
                            "unit_tag": unit_tag,
                            "load_ohm": float(load_ohm),
                            "fault_component": comp,
                            "severity_tier": tier_name,
                            "nominal_relative_multiplier": float(f_mult[comp]),
                            "anchor_relative_multiplier": float(anc_rel),
                            "key": _format_key(f_mult),
                            "multipliers": f_mult,
                        }
                    )
                    sim_idx += 1

            # Exact reference point Cout = 0.70 (100 uF -> 70 uF) on the nominal unit
            if unit_tag == "nominal":
                f_ref = dict(anc_mult)
                f_ref["Cout"] = 0.70
                rows.append(
                    {
                        "filename": f"pair_{sim_idx:05d}.txt",
                        "set": "faulty",
                        "label": "anomalous",
                        "n_faults": 1,
                        "mode": "paired_audit",
                        "role": "paired_fault",
                        "pair_group": pair_group,
                        "unit_tag": unit_tag,
                        "load_ohm": float(load_ohm),
                        "fault_component": "Cout",
                        "severity_tier": "boundary_0p70",
                        "nominal_relative_multiplier": 0.70,
                        "anchor_relative_multiplier": 0.70,
                        "key": _format_key(f_ref),
                        "multipliers": f_ref,
                    }
                )
                sim_idx += 1

    return rows


def build_independent_validation_cohort(
    n_healthy: int = 200,
    n_intermediate_per_mode: int = 30,
    n_inband_per_mode: int = 30,
    n_extrap_healthy: int = 30,
    n_extrap_fault_per_mode: int = 6,
    extrap_load_mult_range: Tuple[float, float] = (2.00, 2.50),
    seed: int = 401,
) -> List[Dict[str, Any]]:
    """Build an independent out-of-cohort LHS validation dataset.

    Contains:
    - ``healthy_inrange``: independent healthy sweeps across ``Rout in [2, 8] ohm``.
    - ``intermediate_single``: single-component faults strictly in the guard band
      between Table 1 healthy and fault limits (never seen during training).
    - ``inband_single``: fresh single-component faults in Table 1 fault intervals.
    - ``extrap_healthy`` & ``extrap_single``: unseen light-load CCM regime
      (default ``Rout in [8, 10] ohm``, ``I_L,min >= 1.25 A``).
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    sim_idx = 0

    def _make_row(
        mults: Dict[str, float],
        stratum: str,
        label: str,
        fault_comp: str,
        n_faults: int,
    ) -> Dict[str, Any]:
        nonlocal sim_idx
        row = {
            "filename": f"ind_{sim_idx:05d}.txt",
            "set": "healthy" if label == "normal" else "faulty",
            "label": label,
            "n_faults": n_faults,
            "mode": "lhs_independent",
            "stratum": stratum,
            "fault_component": fault_comp,
            "load_ohm": round(4.0 * float(mults["Rout"]), 6),
            "key": _format_key(mults),
            "multipliers": mults,
        }
        sim_idx += 1
        return row

    # 1. Independent healthy sweeps in [2, 8] ohm
    u_h = _lhs(n_healthy, len(COMPONENTS_SIX), rng)
    for i in range(n_healthy):
        mults = {
            c: round(
                float(
                    HEALTHY_MULTIPLIER_BANDS[c][0]
                    + u_h[i, j] * (HEALTHY_MULTIPLIER_BANDS[c][1] - HEALTHY_MULTIPLIER_BANDS[c][0])
                ),
                6,
            )
            for j, c in enumerate(COMPONENTS_SIX)
        }
        rows.append(_make_row(mults, "healthy_inrange", "normal", "none", 0))

    # 2. Intermediate (guard-band) single faults across [2, 8] ohm
    for comp in ACTIVE_FAULT_FIVE:
        u_i = _lhs(n_intermediate_per_mode, len(COMPONENTS_SIX), rng)
        for i in range(n_intermediate_per_mode):
            mults = {}
            for j, c in enumerate(COMPONENTS_SIX):
                lo, hi = (
                    INTERMEDIATE_FAULT_BANDS[c] if c == comp else HEALTHY_MULTIPLIER_BANDS[c]
                )
                mults[c] = round(float(lo + u_i[i, j] * (hi - lo)), 6)
            rows.append(_make_row(mults, "intermediate_single", "anomalous", comp, 1))

    # 3. In-band single faults across [2, 8] ohm
    for comp in ACTIVE_FAULT_FIVE:
        u_f = _lhs(n_inband_per_mode, len(COMPONENTS_SIX), rng)
        for i in range(n_inband_per_mode):
            mults = {}
            for j, c in enumerate(COMPONENTS_SIX):
                lo, hi = INBAND_FAULT_BANDS[c] if c == comp else HEALTHY_MULTIPLIER_BANDS[c]
                mults[c] = round(float(lo + u_f[i, j] * (hi - lo)), 6)
            rows.append(_make_row(mults, "inband_single", "anomalous", comp, 1))

    # 4. Extended light-load unseen CCM regime (8..10 ohm)
    u_eh = _lhs(n_extrap_healthy, len(COMPONENTS_SIX), rng)
    for i in range(n_extrap_healthy):
        mults = {}
        for j, c in enumerate(COMPONENTS_SIX):
            lo, hi = extrap_load_mult_range if c == "Rout" else HEALTHY_MULTIPLIER_BANDS[c]
            mults[c] = round(float(lo + u_eh[i, j] * (hi - lo)), 6)
        rows.append(_make_row(mults, "extrap_healthy", "normal", "none", 0))

    for comp in ACTIVE_FAULT_FIVE:
        u_ef = _lhs(n_extrap_fault_per_mode, len(COMPONENTS_SIX), rng)
        for i in range(n_extrap_fault_per_mode):
            mults = {}
            for j, c in enumerate(COMPONENTS_SIX):
                if c == "Rout":
                    lo, hi = extrap_load_mult_range
                elif c == comp:
                    lo, hi = INBAND_FAULT_BANDS[c]
                else:
                    lo, hi = HEALTHY_MULTIPLIER_BANDS[c]
                mults[c] = round(float(lo + u_ef[i, j] * (hi - lo)), 6)
            rows.append(_make_row(mults, "extrap_single", "anomalous", comp, 1))

    return rows
