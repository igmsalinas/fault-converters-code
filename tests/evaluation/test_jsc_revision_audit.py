"""TDD test suite for the JoS (jsc_edge_deployment) reviewer-revision audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.audit_jsc_revision import (
    EXPERIMENT_DIR,
    FlipDirectionSolver,
    JSCRevisionAuditor,
    SensitivityAnalyzer,
)

REQUIRES_EXPERIMENTS = pytest.mark.skipif(
    EXPERIMENT_DIR is None or not EXPERIMENT_DIR.exists(),
    reason="Requires local or sibling fault-converters-data experiments/dataset_01_run_06_corrected artifacts",
)


def test_flip_direction_solver_all_false_alarm_collapse() -> None:
    """When an INT8 model flags every sample anomalous, 100% of flips are 0->1."""
    total, f01, f10, dfp, dfn = FlipDirectionSolver.solve(
        ref_tp=609,
        ref_fp=12,
        cand_precision=748 / 1268,
        cand_recall=1.0,
        discordance_rate=647 / 1268,
    )
    assert total == 647
    assert f01 == 647
    assert f10 == 0
    assert dfp == 508
    assert dfn == -139


def test_flip_direction_solver_bidirectional_flips() -> None:
    """Bidirectional flips (like LSTM ONNX FP16) yield exact integer 0->1 and 1->0 counts."""
    # Ref: TP=569, FP=31 (Pred=600). Cand: TP=567 (dFN=+2), FP=21 (dFP=-10) => Pred=588 (diff=-12)
    # D=34 => 0->1 = (34-12)/2 = 11, 1->0 = (34+12)/2 = 23
    total, f01, f10, dfp, dfn = FlipDirectionSolver.solve(
        ref_tp=569,
        ref_fp=31,
        cand_precision=567 / (567 + 21),
        cand_recall=567 / 748,
        discordance_rate=34 / 1268,
    )
    assert (total, f01, f10, dfp, dfn) == (34, 11, 23, -10, 2)


def test_flip_direction_solver_detects_parity_error() -> None:
    with pytest.raises(ValueError, match="Parity mismatch"):
        FlipDirectionSolver.solve(
            ref_tp=600,
            ref_fp=20,
            cand_precision=600 / 621,
            cand_recall=600 / 748,
            discordance_rate=2 / 1268,  # net_delta=+1, D=2 => odd sum
        )


def test_sensitivity_analyzer_identifies_invariant_gap() -> None:
    rates = [0.0] * 30 + [0.0071, 0.0150, 0.0229]
    res = SensitivityAnalyzer.analyze(rates)
    assert res.max_validated_pct == pytest.approx(0.71)
    assert res.min_rejected_pct == pytest.approx(1.50)
    assert res.counts_by_threshold_pct[0.75] == (31, 2)
    assert res.counts_by_threshold_pct[1.0] == (31, 2)
    assert res.counts_by_threshold_pct[1.49] == (31, 2)
    assert res.counts_by_threshold_pct[1.5] == (32, 1)


@REQUIRES_EXPERIMENTS
def test_ground_truth_experiment_extraction_invariants() -> None:
    """Verify ground-truth invariants directly on dataset_01_run_06_corrected."""
    auditor = JSCRevisionAuditor()
    profiles = auditor.extract_model_profiles()
    assert len(profiles) == 5

    latencies, directions = auditor.extract_latency_and_discordance()
    assert len(latencies) == 45
    assert sum(1 for r in latencies if r.validated) == 37
    assert sum(1 for r in latencies if not r.validated) == 8

    core_dirs = [d for d in directions if not d.is_int8]
    int8_dirs = [d for d in directions if d.is_int8]
    assert len(core_dirs) == 45
    assert len(int8_dirs) == 10

    # Sensitivity invariant gap [0.71%, 1.50%)
    sens = SensitivityAnalyzer.analyze([d.discordance_rate for d in core_dirs])
    assert sens.max_validated_pct == pytest.approx(9 / 1268 * 100.0)
    assert sens.min_rejected_pct == pytest.approx(19 / 1268 * 100.0)
    assert sens.counts_by_threshold_pct[0.75] == (37, 8)
    assert sens.counts_by_threshold_pct[1.0] == (37, 8)
    assert sens.counts_by_threshold_pct[1.49] == (37, 8)

    # All 37 validated configurations incur zero net missed-fault increase
    for d in core_dirs:
        if d.validated:
            assert d.delta_fn <= 0, f"{d.model} {d.backend} increased FN by {d.delta_fn}"

    # All 8 rejected FP32/FP16 configurations: 730 (0->1) vs 52 (1->0)
    rej_core = [d for d in core_dirs if not d.validated]
    assert sum(d.flips_0_to_1 for d in rej_core) == 730
    assert sum(d.flips_1_to_0 for d in rej_core) == 52

    # All 10 CPU INT8 configurations: 100% 0->1 collapse (6,558 flips)
    assert sum(d.flips_0_to_1 for d in int8_dirs) == 6558
    assert sum(d.flips_1_to_0 for d in int8_dirs) == 0


@REQUIRES_EXPERIMENTS
def test_revised_jsc_manuscript_passes_full_revision_audit() -> None:
    """End-to-end verification that papers/jsc_edge_deployment/main.tex satisfies all revisions."""
    auditor = JSCRevisionAuditor()
    report = auditor.audit_manuscript("main.tex")
    assert report.passed, "JoS manuscript revision audit failed:\n" + "\n".join(report.errors)


def test_revision_package_consistency_and_letter_hygiene() -> None:
    """Verify main_marked.tex sync/highlights, GPU latency wording, repo split, and clean letters."""
    auditor = JSCRevisionAuditor()
    report = auditor.audit_revision_package()
    assert report.passed, "JoS revision package audit failed:\n" + "\n".join(report.errors)


def test_resolve_experiment_dir_falls_back_to_sibling_data_repo(tmp_path: Path) -> None:
    """When code repo has no experiments/, resolve sibling fault-converters-data/experiments."""
    code_repo = tmp_path / "fault-converters-code"
    code_repo.mkdir()
    data_exp = tmp_path / "fault-converters-data" / "experiments" / "dataset_01_run_06_corrected"
    probe_dir = data_exp / "carla_conv1d"
    probe_dir.mkdir(parents=True)
    (probe_dir / "model_config.json").write_text('{"name": "carla_conv1d"}', encoding="utf-8")

    resolved = JSCRevisionAuditor.resolve_experiment_dir(code_repo)
    assert resolved == data_exp


def test_resolve_experiment_dir_ignores_unhydrated_lfs_pointer(tmp_path: Path) -> None:
    """Unhydrated Git LFS pointer stubs must not be treated as materialized artifacts."""
    code_repo = tmp_path / "fault-converters-code"
    code_repo.mkdir()
    data_exp = tmp_path / "fault-converters-data" / "experiments" / "dataset_01_run_06_corrected"
    probe_dir = data_exp / "carla_conv1d"
    probe_dir.mkdir(parents=True)
    (probe_dir / "model_config.json").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n",
        encoding="utf-8",
    )

    assert JSCRevisionAuditor.resolve_experiment_dir(code_repo) is None
