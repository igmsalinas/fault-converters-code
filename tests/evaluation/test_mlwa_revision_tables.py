"""Tests for the revised MLWA manuscript tables and load-only ratio audit."""

from __future__ import annotations

import csv
import importlib
import os
import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest


@pytest.fixture
def generated_tables(tmp_path, monkeypatch):
    import scripts.generate_mlwa_submission_artifacts as gen_mod

    original_env = os.environ.get("MLWA_PAPER_DIR")
    monkeypatch.setenv("MLWA_PAPER_DIR", str(tmp_path))
    gen = importlib.reload(gen_mod)
    assert gen.PAPER_DIR == tmp_path
    assert gen.TAB_DIR == tmp_path / "tables"
    gen.build_all_tables()
    try:
        yield gen, tmp_path
    finally:
        if original_env is None:
            monkeypatch.delenv("MLWA_PAPER_DIR", raising=False)
        else:
            monkeypatch.setenv("MLWA_PAPER_DIR", original_env)
        importlib.reload(gen_mod)


def test_build_all_tables_writes_revision_tables(generated_tables):
    gen, paper_dir = generated_tables
    tables_dir = paper_dir / "tables"
    expected = {
        "table00_datasets.tex": r"\label{tab:datasets}",
        "table07a_independent_cohort.tex": r"\label{tab:independent_cohort}",
        "table07b_load_holdout.tex": r"\label{tab:load_holdout}",
        "table08_operating_points.tex": r"\label{tab:operating_points}",
    }
    for filename, label in expected.items():
        path = tables_dir / filename
        assert path.exists(), f"Missing generated table: {filename}"
        assert label in path.read_text(encoding="utf-8")
    assert not (tables_dir / "table07_independent_and_load_holdout.tex").exists()


def test_table05_and_table02_revisions(generated_tables):
    _, paper_dir = generated_tables
    tables_dir = paper_dir / "tables"

    tex5 = (tables_dir / "table05_paired_ratio_audit.tex").read_text(encoding="utf-8")
    assert "Load-only" in tex5
    assert "Oracle ($R{+}$unit)" in tex5
    assert "Known-$R$" not in tex5
    assert tex5.index("Load-only") < tex5.index("Oracle ($R{+}$unit)")
    assert "Res. band" not in tex5

    body = tex5.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    data_lines = [
        line.strip()
        for line in body.splitlines()
        if line.strip() and not line.strip().startswith(r"\addlinespace")
    ]
    assert len(data_lines) == 15
    for line in data_lines:
        columns = [cell.strip().rstrip(r"\\").strip() for cell in line.split("&")]
        assert len(columns) == 11

    tex2 = (tables_dir / "table02_variable_load_benchmark.tex").read_text(encoding="utf-8")
    assert "Time" not in tex2
    assert "d=10" not in tex2


def _parse_tabular_data_rows(tex: str) -> List[List[str]]:
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    rows: List[List[str]] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cells = [cell.strip() for cell in stripped.split("&")]
        cells[-1] = cells[-1].removesuffix(r"\\").strip()
        rows.append(cells)
    return rows


def _parse_tabular_blocks(tex: str) -> List[List[List[str]]]:
    blocks: List[List[List[str]]] = []
    for part in tex.split(r"\begin{tabular}")[1:]:
        body = part.split(r"\end{tabular}", 1)[0]
        blocks.append(_parse_tabular_data_rows(body))
    return blocks


def test_table08_operating_points_full_expected_matrix(generated_tables):
    _, paper_dir = generated_tables
    tex8 = (paper_dir / "tables" / "table08_operating_points.tex").read_text(encoding="utf-8")
    blocks = _parse_tabular_blocks(tex8)
    assert len(blocks) == 2
    global_rows, load_rows = blocks
    # 0.15 dB columns: means over 30 noise realizations, recomputed from repeated_noise.csv.
    expected_global = [
        [r"\textbf{SSA-ratio Transformer (10 seeds)}", "90", "2.7", "64", "91", "6.4", "43", "59", "78", "8.3", "33"],
        ["Mahalanobis (Ledoit--Wolf)", "83", "3.0", "59", "100", "100", "5.0", "43", "61", "7.0", "32"],
        [r"PCA (99\% var., $d=4$)", "60", "2.0", "61", "61", "3.5", "48", "52", "43", "5.0", "31"],
        [r"SSA residual (uniform $L_2$)", "96", "6.0", "46", "100", "100", "5.0", "53", "88", "3.0", "61"],
        ["SSA residual (healthy RMS)", "77", "4.0", "50", "77", "5.0", "45", "49", "56", "2.0", "60"],
    ]
    # Healthy-RMS decisions were not archived per sweep, so that detector is omitted here.
    expected_load = [
        [r"\textbf{SSA-ratio Transformer (10 seeds)}", "20", "2.7", "87", "74", "19", "59"],
        ["Mahalanobis (Ledoit--Wolf)", "6.1", "7.5", "72", "56", "38", "28"],
        [r"PCA (99\% var., $d=4$)", "9.1", "3.0", "64", "32", "27", "36"],
        [r"SSA residual (uniform $L_2$)", "0", "4.5", "84", "90", "100$^{a}$", "51"],
    ]
    assert global_rows == expected_global
    assert load_rows == expected_load
    assert r"\resizebox" not in tex8
    assert r"\begin{table*}[!htb]" in tex8
    assert "(a) Global operating points" in tex8
    assert "(b) Load-stratified independent-cohort rates" in tex8
    assert "PPV recal." in tex8
    assert "decisions were not archived" in tex8
    assert "2.2\\% at $2$--$4\\,\\Omega$ ($n=27$)" in tex8


def two_figures(value: float) -> str:
    """Independent statement of the rounding rule for percentages."""
    if value == 0:
        return "0"
    return f"{value:.1f}" if float(f"{value:.1f}") < 10 else f"{value:.0f}"


def _parse_table07b_rows(tex: str) -> Dict[str, List[Tuple[str, List[str]]]]:
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    scenarios: Dict[str, List[Tuple[str, List[str]]]] = {}
    current: str | None = None
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(r"\midrule"):
            continue
        if stripped.startswith(r"\multicolumn"):
            if "extrapolation" in stripped:
                current = "extrapolation_2p5_6p5"
            elif "interpolation" in stripped:
                current = "interpolation_excl_3p5_5p5"
            else:
                raise AssertionError(f"Unexpected scenario row: {stripped}")
            assert current not in scenarios
            scenarios[current] = []
            continue
        assert current is not None
        cells = [cell.strip() for cell in stripped.split("&")]
        cells[-1] = cells[-1].removesuffix(r"\\").strip()
        assert len(cells) == 10, cells
        scenarios[current].append((cells[0], cells[1:]))
    return scenarios


def test_table07b_rows_match_unseen_load_holdout_csv(generated_tables):
    gen, paper_dir = generated_tables
    tex7b = (paper_dir / "tables" / "table07b_load_holdout.tex").read_text(encoding="utf-8")
    parsed = _parse_table07b_rows(tex7b)
    scenarios = ["extrapolation_2p5_6p5", "interpolation_excl_3p5_5p5"]
    assert list(parsed.keys()) == scenarios
    detector_labels = {
        "carla_transformer_ssa": r"\textbf{SSA-ratio Transformer (5 seeds)}",
        "carla_transformer_heuristic": "Heuristic negatives (5 seeds)",
        "mahalanobis_lw": "Mahalanobis (Ledoit--Wolf)",
        "pca_var99": r"PCA (99\% var., $d=4$)",
        "ssa_residual_restricted_R": "SSA residual (train-$R$ bounds)",
        "ssa_residual_wide_R": "SSA residual (wide-$R$ bounds)",
    }
    csv_rows = gen._load_csv("unseen_load_holdout.csv")
    for scenario in scenarios:
        rows = parsed[scenario]
        assert [label for label, _ in rows] == list(detector_labels.values())
        by_label = dict(rows)
        for detector, label in detector_labels.items():
            def split_mean(split: str, column: str) -> float:
                values = [
                    float(r[column])
                    for r in csv_rows
                    if r["scenario"] == scenario
                    and r["detector"] == detector
                    and r["eval_split"] == split
                ]
                assert values, f"No CSV rows for {scenario}/{detector}/{split}"
                return float(np.mean(values))

            expected = [
                f"{two_figures(split_mean('unseen_clean', 'fpr_p975') * 100)}\\%",
                f"{two_figures(split_mean('unseen_noisy015_recalibrated', 'fpr_p975') * 100)}\\%",
                f"{split_mean('unseen_clean', 'zero_p975_f1'):.2f}",
                f"{split_mean('unseen_clean', 'auc_pr_pi05'):.2f}",
                f"{split_mean('unseen_noisy015_recalibrated', 'zero_p975_f1'):.2f}",
                f"{split_mean('unseen_noisy015_recalibrated', 'auc_pr_pi05'):.2f}",
                f"{two_figures(split_mean('unseen_clean', 'matched_fpr05_recall') * 100)}\\%",
                f"{split_mean('seen_clean', 'zero_p975_f1'):.2f}",
                f"{two_figures(split_mean('unseen_noisy015_recalibrated', 'matched_fpr05_recall') * 100)}\\%",
            ]
            actual = [cell.strip().strip("$") for cell in by_label[label]]
            assert actual == expected, f"Mismatch for {scenario}/{detector}"
    assert r"\resizebox" not in tex7b
    assert r"\begin{table}[!htb]" in tex7b
    assert r"Rec.@5\%" in tex7b
    assert "FPR rec." in tex7b


def test_table07a_and_table07b_values(generated_tables):
    _, paper_dir = generated_tables
    tables_dir = paper_dir / "tables"
    tex7a = (tables_dir / "table07a_independent_cohort.tex").read_text(encoding="utf-8")
    tex7b = (tables_dir / "table07b_load_holdout.tex").read_text(encoding="utf-8")
    combined = tex7a + tex7b
    assert not re.search(r"0\.\d{3}", combined)
    assert "$0.83$" in tex7a
    assert "$0.66$" in tex7b
    assert "$0.75$" in tex7b
    # Clean columns use frozen detectors; noisy columns use recalibrated thresholds/banks.
    assert "frozen thresholds and reference banks unchanged" in tex7a
    assert r"recal. $\mathrm{AP}_{0.05}$" in tex7a
    assert "FPR rec." in tex7b
    assert r"Rec.@5\% FPR" in tex7b
    for value in ("44\\%", "35\\%", "30\\%", "23\\%", "15\\%"):
        assert value in tex7b


def _eq3_response(
    freqs: np.ndarray,
    base: Any,
    multipliers: Tuple[float, float, float, float, float, float],
) -> np.ndarray:
    """Independent implementation of Eq. (3) in the manuscript."""
    m_c, m_rc, m_l, m_rl, m_r1, m_r = multipliers
    c = m_c * base.capacitance
    rc = m_rc * base.esr_cap
    l = m_l * base.inductance
    rl = m_rl * base.esr_ind
    r1 = m_r1 * base.rds
    r2 = base.effective_rds_low
    r = m_r * base.load
    d = base.duty
    vin = base.vin
    rs = rl + d * r1 + (1.0 - d) * r2
    il = d * vin / (r + rs)
    veff = vin - il * (r1 - r2)
    s = 1j * 2.0 * np.pi * freqs
    a0 = r + rs
    a1 = l + c * (rs * (r + rc) + r * rc)
    a2 = l * c * (r + rc)
    return veff * r * (1.0 + s * c * rc) / (a0 + a1 * s + a2 * s * s)


def test_compute_paired_load_only_error_analytical_eq3():
    from src.data.physics_anomaly import BuckConverter
    from src.evaluation.ratio_audit import compute_paired_load_only_error

    base = BuckConverter(include_parasitic_drop=True, rds_low=0.0)
    freqs = np.logspace(np.log10(100.0), np.log10(50000.0), 101)
    anchor_load_multiplier = 2.0  # actual load R = 8 ohm, other components nominal
    fault_component = "Esr_C"
    fault_multiplier = 2.5
    nominal = (1.0, 1.0, 1.0, 1.0, 1.0, anchor_load_multiplier)
    faulty = (1.0, fault_multiplier, 1.0, 1.0, 1.0, anchor_load_multiplier)

    h_healthy = _eq3_response(freqs, base, nominal)
    h_fault = _eq3_response(freqs, base, faulty)

    # Independent Eq. (3) evaluation: Gamma(R_anchor) with only Esr_C faulty.
    gamma_manual = _eq3_response(freqs, base, faulty) / _eq3_response(freqs, base, nominal)
    expected_exact = float(
        np.linalg.norm(h_healthy * gamma_manual - h_fault) / np.linalg.norm(h_fault)
    )
    result_exact = compute_paired_load_only_error(
        h_healthy=h_healthy,
        h_fault=h_fault,
        frequencies=freqs,
        base_converter=base,
        anchor_load_multiplier=anchor_load_multiplier,
        fault_component=fault_component,
        fault_nominal_multiplier=fault_multiplier,
    )
    assert expected_exact < 1e-12
    assert result_exact == pytest.approx(expected_exact, abs=1e-13)

    # Non-zero error case: compare against the independent Eq. (3) prediction.
    h_fault_perturbed = h_fault * (1.0 + 0.01 * np.exp(1j * np.linspace(0.0, 2.0, freqs.size)))
    expected_perturbed = float(
        np.linalg.norm(h_healthy * gamma_manual - h_fault_perturbed)
        / np.linalg.norm(h_fault_perturbed)
    )
    result_perturbed = compute_paired_load_only_error(
        h_healthy=h_healthy,
        h_fault=h_fault_perturbed,
        frequencies=freqs,
        base_converter=base,
        anchor_load_multiplier=anchor_load_multiplier,
        fault_component=fault_component,
        fault_nominal_multiplier=fault_multiplier,
    )
    assert result_perturbed == pytest.approx(expected_perturbed, abs=1e-13)
    assert result_perturbed > 1e-4

    # Using the nominal load instead of the actual anchor load must be worse.
    gamma_nominal_load = _eq3_response(
        freqs, base, (1.0, fault_multiplier, 1.0, 1.0, 1.0, 1.0)
    ) / _eq3_response(freqs, base, (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    expected_wrong_load = float(
        np.linalg.norm(h_healthy * gamma_nominal_load - h_fault) / np.linalg.norm(h_fault)
    )
    assert expected_wrong_load > 1e-2
    assert result_exact < expected_wrong_load


def test_load_only_csv_regeneration_matches_archived(tmp_path, monkeypatch):
    import scripts.compute_paired_load_only as load_only_mod
    from scripts.generate_mlwa_submission_artifacts import RESULTS_DIR

    out_csv = tmp_path / "paired_ratio_load_only.csv"
    monkeypatch.setattr(load_only_mod, "OUT_CSV", out_csv)
    monkeypatch.setattr(load_only_mod, "ROOT", tmp_path)
    load_only_mod.main()

    with out_csv.open("r", encoding="utf-8", newline="") as stream:
        regenerated = list(csv.DictReader(stream))
        regenerated_fields = list(regenerated[0].keys())
    with (RESULTS_DIR / "paired_ratio_load_only.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        archived = list(csv.DictReader(stream))
        archived_fields = list(archived[0].keys())

    assert regenerated_fields == archived_fields
    assert len(regenerated) == len(archived) == 135
    text_fields = ["filename", "fault_component", "load_ohm", "unit_tag", "severity_tier"]
    numeric_fields = [
        "nom_ratio_rel_fault_l2",
        "load_only_rel_fault_l2",
        "known_load_rel_fault_l2",
    ]
    for new_row, old_row in zip(regenerated, archived):
        for field in text_fields:
            assert new_row[field] == old_row[field]
        for field in numeric_fields:
            assert abs(float(new_row[field]) - float(old_row[field])) <= 1e-12


def test_load_only_csv_rows_and_oracle_medians(generated_tables):
    gen, _ = generated_tables
    csv_path = gen.RESULTS_DIR / "paired_ratio_load_only.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows: List[Dict[str, str]] = list(csv.DictReader(stream))
    assert len(rows) == 135
    assert list(rows[0].keys()) == [
        "filename",
        "fault_component",
        "load_ohm",
        "unit_tag",
        "severity_tier",
        "nom_ratio_rel_fault_l2",
        "load_only_rel_fault_l2",
        "known_load_rel_fault_l2",
    ]

    expected_medians: Dict[str, Tuple[float, float, float]] = {
        "Cout": (9.55, 17.21, 25.31),
        "Lout": (5.28, 14.08, 27.77),
        "Esr_C": (0.44, 1.22, 3.01),
        "Esr_L": (0.84, 2.74, 6.77),
        "Rds_1": (0.24, 0.38, 0.79),
    }
    for component, expected in expected_medians.items():
        for load, expected_value in zip((2.0, 4.0, 8.0), expected):
            values = [
                float(row["load_only_rel_fault_l2"])
                for row in rows
                if row["fault_component"] == component
                and abs(float(row["load_ohm"]) - load) < 1e-6
            ]
            median_pct = float(np.median(values)) * 100.0
            assert median_pct == pytest.approx(expected_value, abs=0.01)

    global_median_pct = float(np.median([float(r["load_only_rel_fault_l2"]) for r in rows])) * 100.0
    assert global_median_pct == pytest.approx(1.219, abs=0.01)

    # Nominal and known-load columns match the archived paired audit.
    with (gen.RESULTS_DIR / "paired_ratio_audit.csv").open("r", encoding="utf-8", newline="") as stream:
        archived = {row["filename"]: row for row in csv.DictReader(stream)}
    for row in rows:
        match = archived[row["filename"]]
        assert float(row["nom_ratio_rel_fault_l2"]) == pytest.approx(
            float(match["nom_ratio_rel_fault_l2"]), abs=1e-6
        )
        assert float(row["known_load_rel_fault_l2"]) == pytest.approx(
            float(match["known_load_rel_fault_l2"]), abs=1e-6
        )


def test_rounding_helpers_and_transformer_false_positives(generated_tables):
    gen, paper_dir = generated_tables
    assert [gen._pct(v) for v in (0, 3.571, 9.94, 9.96, 19.697, 100)] == ["0", "3.6", "9.9", "10", "20", "100"]
    assert [gen._err(v) for v in (0.0952, 0.759, 0.0004, 0)] == ["0.095", "0.76", "$<$0.001", "0"]
    assert gen._err_pct(0.38) == "0.38" and gen._err_pct(17.2) == "17"
    assert gen._pval(0.001953125) == "0.002"

    rows = gen._load_csv("ablation_transformer_10seed_zero_label.csv")
    fps = gen.ablation_false_positives(rows)
    assert (float(np.mean(fps)), min(fps), max(fps)) == (2.5, 0, 6)
    broken = [dict(r) for r in rows]
    for row in broken:
        if row["regime"] == "tf_physics_ssa_fixed_load":
            row["zero_p975_precision"] = "0.97"
            break
    with pytest.raises(ValueError):
        gen.ablation_false_positives(broken)
    tex2 = (paper_dir / "tables" / "table02_variable_load_benchmark.tex").read_text(encoding="utf-8")
    assert "2.5 (0--6)" in tex2
