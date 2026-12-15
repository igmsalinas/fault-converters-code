"""TDD unit tests for the MLWA PSIM validation cohort designer."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.cohort_designer import (
    INTERMEDIATE_FAULT_BANDS,
    PAIRED_AUDIT_SEVERITIES,
    CohortSpec,
    build_independent_validation_cohort,
    build_paired_ratio_audit_cohort,
    check_buck_ccm_margin,
)
from src.evaluation.physical_residual import DEFAULT_HEALTHY_BOUNDS


def test_ccm_margin_positive_up_to_10_ohm_at_min_inductance():
    # Worst-case lightest load 10 ohm, minimum inductance 80 uH (0.4x nominal)
    valley = check_buck_ccm_margin(
        vin=50.0,
        duty=0.40,
        fsw=100_000.0,
        load_ohm=10.0,
        inductance_h=80e-6,
    )
    assert valley > 1.0  # strictly in CCM with > 1 A margin


def test_paired_ratio_audit_cohort_holds_background_and_load_identical():
    rows = build_paired_ratio_audit_cohort(
        loads_ohm=(2.0, 4.0, 8.0),
        n_random_anchors_per_load=4,
        seed=301,
    )
    # 15 anchors + 15 * 5 * 3 paired faults + 3 exact Cout=0.70 nominal check points = 243
    assert len(rows) == 243

    anchors = {r["pair_group"]: r for r in rows if r["role"] == "anchor"}
    assert len(anchors) == 15

    # Every paired fault must share exact load and exact non-faulted components with its anchor
    faults = [r for r in rows if r["role"] == "paired_fault"]
    assert len(faults) == 228
    all_comps = ("Cout", "Esr_C", "Lout", "Esr_L", "Rds_1", "Rout")
    for frow in faults:
        anc = anchors[frow["pair_group"]]
        target = frow["fault_component"]
        assert target in PAIRED_AUDIT_SEVERITIES
        for comp in all_comps:
            if comp == target:
                assert frow["multipliers"][comp] != anc["multipliers"][comp]
            else:
                assert frow["multipliers"][comp] == pytest.approx(
                    anc["multipliers"][comp], abs=1e-12
                )
        # Verify anchor-relative ratio is recorded accurately
        expected_rel = frow["multipliers"][target] / anc["multipliers"][target]
        assert frow["anchor_relative_multiplier"] == pytest.approx(expected_rel, rel=1e-9)

    # All filenames must be unique
    fnames = [r["filename"] for r in rows]
    assert len(fnames) == len(set(fnames))


def test_independent_validation_cohort_covers_healthy_intermediate_inband_and_extrapolation():
    rows = build_independent_validation_cohort(
        n_healthy=200,
        n_intermediate_per_mode=30,
        n_inband_per_mode=30,
        n_extrap_healthy=30,
        n_extrap_fault_per_mode=6,
        seed=401,
    )
    assert len(rows) == 200 + 150 + 150 + 30 + 30  # 560

    healthy = [r for r in rows if r["stratum"] == "healthy_inrange"]
    inter = [r for r in rows if r["stratum"] == "intermediate_single"]
    inband = [r for r in rows if r["stratum"] == "inband_single"]
    extrap_h = [r for r in rows if r["stratum"] == "extrap_healthy"]
    extrap_f = [r for r in rows if r["stratum"] == "extrap_single"]

    assert len(healthy) == 200
    assert len(inter) == 150
    assert len(inband) == 150
    assert len(extrap_h) == 30
    assert len(extrap_f) == 30

    # Check healthy bounds strictly honored
    for r in healthy:
        assert r["label"] == "normal"
        for comp, (lo, hi) in DEFAULT_HEALTHY_BOUNDS.items():
            val = r["multipliers"][comp]
            assert lo <= val <= hi

    # Check intermediate faults lie strictly in guard band while non-faulted stay healthy
    for r in inter:
        assert r["label"] == "anomalous"
        fc = r["fault_component"]
        lo_g, hi_g = INTERMEDIATE_FAULT_BANDS[fc]
        assert lo_g <= r["multipliers"][fc] <= hi_g
        for comp, (lo, hi) in DEFAULT_HEALTHY_BOUNDS.items():
            if comp != fc:
                assert lo <= r["multipliers"][comp] <= hi

    # Check extrapolation load bounds strictly in (2.0, 2.5]x nominal = (8, 10] ohm
    for r in extrap_h + extrap_f:
        assert 2.0 <= r["multipliers"]["Rout"] <= 2.5

    # Unique filenames & deterministic reproducibility
    fnames = [r["filename"] for r in rows]
    assert len(fnames) == len(set(fnames))
    rows2 = build_independent_validation_cohort(
        n_healthy=200,
        n_intermediate_per_mode=30,
        n_inband_per_mode=30,
        n_extrap_healthy=30,
        n_extrap_fault_per_mode=6,
        seed=401,
    )
    assert [r["multipliers"] for r in rows] == [r["multipliers"] for r in rows2]
