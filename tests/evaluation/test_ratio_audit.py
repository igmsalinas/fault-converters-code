"""TDD unit tests for matched healthy-fault nominal-load SSA ratio discrepancy audit."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.physics_anomaly import BuckConverter
from src.evaluation.physical_residual import evaluate_buck_ssa_response
from src.evaluation.ratio_audit import (
    DEFAULT_AUDIT_BANDS_HZ,
    compute_paired_ratio_discrepancy,
)


def _log_frequencies(n_points: int = 101) -> np.ndarray:
    return np.logspace(np.log10(100.0), np.log10(50_000.0), n_points, dtype=np.float64)


def test_reproduces_editorial_analytical_check_cout_100_to_70_uf():
    """Verify exact match with Adrián Amor's independent analytical calculation:

    Nominal Buck (Rds_2 = 0), 101 log points 100 Hz..50 kHz, C: 100 -> 70 uF:
      - 2 ohm: e / ||H_fault||_2 = 13.98%, e / ||H_fault - H_healthy||_2 = 65.79%
      - 4 ohm: 0% by construction
      - 8 ohm: e / ||H_fault||_2 = 25.20%, e / ||H_fault - H_healthy||_2 = 37.29%
    """
    freqs = _log_frequencies(101)
    omega = 2.0 * np.pi * freqs
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    expected = {
        2.0: (0.1398, 0.6579),
        4.0: (0.0, 0.0),
        8.0: (0.2520, 0.3729),
    }

    for load_ohm, (exp_rel_fault, exp_rel_delta) in expected.items():
        r_mult = load_ohm / 4.0
        anc = {
            "Cout": 1.0,
            "Esr_C": 1.0,
            "Lout": 1.0,
            "Esr_L": 1.0,
            "Rds_1": 1.0,
            "Rout": r_mult,
        }
        flt = dict(anc)
        flt["Cout"] = 0.70

        m_anc = np.array([anc["Cout"], anc["Esr_C"], anc["Lout"], anc["Esr_L"], anc["Rds_1"], anc["Rout"]])
        m_flt = np.array([flt["Cout"], flt["Esr_C"], flt["Lout"], flt["Esr_L"], flt["Rds_1"], flt["Rout"]])

        h_anc = evaluate_buck_ssa_response(m_anc, omega, base)
        h_flt = evaluate_buck_ssa_response(m_flt, omega, base)

        res = compute_paired_ratio_discrepancy(
            h_healthy=h_anc,
            h_fault=h_flt,
            frequencies=freqs,
            base_converter=base,
            anchor_multipliers=anc,
            fault_component="Cout",
            fault_nominal_multiplier=0.70,
        )
        assert res["nom_ratio_rel_fault_l2"] == pytest.approx(exp_rel_fault, abs=5e-4)
        assert res["nom_ratio_rel_delta_l2"] == pytest.approx(exp_rel_delta, abs=5e-4)
        # Oracle known-load ratio must be exact (0) on exact analytical SSA spectra
        assert res["known_load_rel_fault_l2"] < 1e-12


def test_distinguishes_nominal_vs_anchor_relative_multiplier_and_per_band_errors():
    freqs = _log_frequencies(101)
    omega = 2.0 * np.pi * freqs
    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)

    # Non-nominal healthy unit at 8 ohm with Cout = 1.15x nominal
    anc = {
        "Cout": 1.15,
        "Esr_C": 0.80,
        "Lout": 0.90,
        "Esr_L": 1.10,
        "Rds_1": 1.40,
        "Rout": 2.00,
    }
    flt = dict(anc)
    flt["Esr_C"] = 4.00  # 4.0x nominal = 5.0x anchor

    m_anc = np.array([anc["Cout"], anc["Esr_C"], anc["Lout"], anc["Esr_L"], anc["Rds_1"], anc["Rout"]])
    m_flt = np.array([flt["Cout"], flt["Esr_C"], flt["Lout"], flt["Esr_L"], flt["Rds_1"], flt["Rout"]])
    h_anc = evaluate_buck_ssa_response(m_anc, omega, base)
    h_flt = evaluate_buck_ssa_response(m_flt, omega, base)

    res = compute_paired_ratio_discrepancy(
        h_healthy=h_anc,
        h_fault=h_flt,
        frequencies=freqs,
        base_converter=base,
        anchor_multipliers=anc,
        fault_component="Esr_C",
        fault_nominal_multiplier=4.00,
    )
    assert res["nominal_relative_multiplier"] == pytest.approx(4.00)
    assert res["anchor_relative_multiplier"] == pytest.approx(4.00 / 0.80)
    # Using anchor-relative multiplier should differ from nominal-relative when anchor != 1.0
    assert res["nom_ratio_rel_fault_l2"] != pytest.approx(res["anchor_rel_nom_load_rel_fault_l2"])
    # Directional cosine alignment should be reported in [-1, 1]
    assert -1.0 <= res["nom_ratio_delta_cosine"] <= 1.0
    # Per-band errors must exist for every band
    for band_name in DEFAULT_AUDIT_BANDS_HZ:
        assert f"band_{band_name}_nom_rel_fault_l2" in res
        assert np.isfinite(res[f"band_{band_name}_nom_rel_fault_l2"])
