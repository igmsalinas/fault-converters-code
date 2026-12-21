"""Exact discrepancy audit for the nominal-load SSA transfer-ratio operator.

Quantifies how accurately a synthetic fault view ``H_healthy(R) * Gamma(4 ohm)``
reproduces the true switched-PSIM faulty spectrum ``H_fault(R)`` on matched
healthy-fault pairs sharing identical load and background tolerances, across:
1. Nominal-load ratio with nominal-relative fault multiplier (training protocol).
2. Nominal-load ratio with anchor-relative fault multiplier (isolating pure
   load mismatch from anchor-unit manufacturing tolerances).
3. Oracle known-load / known-background ratio (reference upper bound).

Reports both spectrum-normalized error ``e / ||H_fault||_2``, fault-delta-normalized
error ``e / ||H_fault - H_healthy||_2``, directional cosine alignment of the fault
perturbation vector, and frequency-band breakdowns (DC, LC resonance, mid-inductive,
and high-frequency ESR band).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from ..data.physics_anomaly import BuckConverter
from .physical_residual import PARAM_NAMES, evaluate_buck_ssa_response

DEFAULT_AUDIT_BANDS_HZ: Dict[str, Tuple[float, float]] = {
    "dc_low": (100.0, 400.0),
    "resonance": (700.0, 2000.0),
    "mid_ind": (2000.0, 8000.0),
    "hf_esr": (8000.0, 50000.0),
}

_COMP_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(PARAM_NAMES)}


def _complex_l2(vec: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.abs(vec) ** 2)))


def _real_cosine(a: np.ndarray, b: np.ndarray) -> float:
    va = np.concatenate([a.real, a.imag])
    vb = np.concatenate([b.real, b.imag])
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-15 or nb < 1e-15:
        return float("nan")
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _dict_to_mult_vec(mults: Mapping[str, float]) -> np.ndarray:
    return np.array([float(mults[c]) for c in PARAM_NAMES], dtype=np.float64)


def compute_paired_load_only_error(
    h_healthy: np.ndarray,
    h_fault: np.ndarray,
    frequencies: np.ndarray,
    base_converter: BuckConverter,
    anchor_load_multiplier: float,
    fault_component: str,
    fault_nominal_multiplier: float,
) -> float:
    """Relative L2 error of the load-only ratio prediction ``H_healthy * Gamma(R_anchor)``.

    ``Gamma`` is the fault-to-healthy transfer-function ratio of Eq. (3)
    evaluated with the anchor's actual load multiplier and nominal values for
    every other component; only ``fault_component`` moves to its fault
    multiplier. Returns ``||H_healthy * Gamma - H_fault||_2 / ||H_fault||_2``.
    """
    if fault_component not in _COMP_TO_INDEX or fault_component == "Rout":
        raise ValueError(f"Unsupported fault_component: {fault_component!r}")

    freqs = np.asarray(frequencies, dtype=np.float64)
    omega = 2.0 * np.pi * freqs
    h_h = np.asarray(h_healthy, dtype=np.complex128)
    h_f = np.asarray(h_fault, dtype=np.complex128)
    norm_fault = max(_complex_l2(h_f), 1e-15)

    comp_idx = _COMP_TO_INDEX[fault_component]
    m_load = np.ones(6, dtype=np.float64)
    m_load[_COMP_TO_INDEX["Rout"]] = float(anchor_load_multiplier)
    m_load_flt = m_load.copy()
    m_load_flt[comp_idx] = float(fault_nominal_multiplier)

    gamma_load = evaluate_buck_ssa_response(
        m_load_flt, omega, base_converter
    ) / evaluate_buck_ssa_response(m_load, omega, base_converter)
    h_synth_load = h_h * gamma_load
    return _complex_l2(h_synth_load - h_f) / norm_fault


def compute_paired_ratio_discrepancy(
    h_healthy: np.ndarray,
    h_fault: np.ndarray,
    frequencies: np.ndarray,
    base_converter: BuckConverter,
    anchor_multipliers: Mapping[str, float],
    fault_component: str,
    fault_nominal_multiplier: float,
    bands_hz: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Compute exact approximation metrics on a matched healthy-fault spectrum pair."""
    if fault_component not in _COMP_TO_INDEX or fault_component == "Rout":
        raise ValueError(f"Unsupported fault_component: {fault_component!r}")

    freqs = np.asarray(frequencies, dtype=np.float64)
    omega = 2.0 * np.pi * freqs
    h_h = np.asarray(h_healthy, dtype=np.complex128)
    h_f = np.asarray(h_fault, dtype=np.complex128)
    delta_true = h_f - h_h

    norm_fault = max(_complex_l2(h_f), 1e-15)
    norm_delta = max(_complex_l2(delta_true), 1e-15)

    comp_idx = _COMP_TO_INDEX[fault_component]
    nom_mult = float(fault_nominal_multiplier)
    anc_val = float(anchor_multipliers[fault_component])
    anc_rel_mult = nom_mult / anc_val

    # 1. Nominal plant at 4 ohm
    m_nom = np.ones(6, dtype=np.float64)
    h_nom_0 = evaluate_buck_ssa_response(m_nom, omega, base_converter)

    # 1a. Training operator: nominal-load ratio with nominal-relative multiplier
    m_nom_flt = m_nom.copy()
    m_nom_flt[comp_idx] = nom_mult
    gamma_nom = evaluate_buck_ssa_response(m_nom_flt, omega, base_converter) / h_nom_0
    h_synth_nom = h_h * gamma_nom

    # 1b. Anchor-relative multiplier evaluated at nominal load (4 ohm)
    m_nom_anc_rel = m_nom.copy()
    m_nom_anc_rel[comp_idx] = anc_rel_mult
    gamma_anc_rel_nom = evaluate_buck_ssa_response(m_nom_anc_rel, omega, base_converter) / h_nom_0
    h_synth_anc_rel = h_h * gamma_anc_rel_nom

    # 2. Oracle known-load / known-background ratio
    m_anc = _dict_to_mult_vec(anchor_multipliers)
    m_flt_true = m_anc.copy()
    m_flt_true[comp_idx] = nom_mult
    gamma_known = evaluate_buck_ssa_response(
        m_flt_true, omega, base_converter
    ) / evaluate_buck_ssa_response(m_anc, omega, base_converter)
    h_synth_known = h_h * gamma_known

    e_nom = _complex_l2(h_synth_nom - h_f)
    e_anc_rel = _complex_l2(h_synth_anc_rel - h_f)
    e_known = _complex_l2(h_synth_known - h_f)

    out: Dict[str, float] = {
        "nominal_relative_multiplier": nom_mult,
        "anchor_relative_multiplier": anc_rel_mult,
        "true_delta_rel_fault_l2": _complex_l2(delta_true) / norm_fault,
        "nom_ratio_rel_fault_l2": e_nom / norm_fault,
        "nom_ratio_rel_delta_l2": e_nom / norm_delta,
        "nom_ratio_delta_cosine": _real_cosine(h_synth_nom - h_h, delta_true),
        "anchor_rel_nom_load_rel_fault_l2": e_anc_rel / norm_fault,
        "anchor_rel_nom_load_rel_delta_l2": e_anc_rel / norm_delta,
        "anchor_rel_nom_load_delta_cosine": _real_cosine(h_synth_anc_rel - h_h, delta_true),
        "known_load_rel_fault_l2": e_known / norm_fault,
        "known_load_rel_delta_l2": e_known / norm_delta,
        "known_load_delta_cosine": _real_cosine(h_synth_known - h_h, delta_true),
    }

    bands = bands_hz or DEFAULT_AUDIT_BANDS_HZ
    for bname, (f_lo, f_hi) in bands.items():
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            out[f"band_{bname}_nom_rel_fault_l2"] = float("nan")
            out[f"band_{bname}_nom_rel_delta_l2"] = float("nan")
            out[f"band_{bname}_known_rel_fault_l2"] = float("nan")
            continue
        bf_norm = max(_complex_l2(h_f[mask]), 1e-15)
        bd_norm = max(_complex_l2(delta_true[mask]), 1e-15)
        be_nom = _complex_l2((h_synth_nom - h_f)[mask])
        be_known = _complex_l2((h_synth_known - h_f)[mask])
        out[f"band_{bname}_nom_rel_fault_l2"] = be_nom / bf_norm
        out[f"band_{bname}_nom_rel_delta_l2"] = be_nom / bd_norm
        out[f"band_{bname}_known_rel_fault_l2"] = be_known / bf_norm

    return out
