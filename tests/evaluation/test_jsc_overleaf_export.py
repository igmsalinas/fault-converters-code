"""TDD test suite for the standalone JoS Overleaf revision project exporter."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.evaluation.jsc_overleaf_export import JSCOverleafExporter


ROOT = Path(__file__).resolve().parents[2]
JSC_SOURCE = ROOT / "papers" / "jsc_edge_deployment"


def test_jsc_overleaf_exporter_creates_clean_project_and_zip(tmp_path: Path) -> None:
    """Exported JoS Overleaf bundle contains only referenced figures, passes validation, and zips cleanly."""
    output_dir = tmp_path / "jsc-edge-deployment-revision"
    zip_path = tmp_path / "jsc-edge-deployment-revision.zip"

    exporter = JSCOverleafExporter(source_dir=JSC_SOURCE)
    result = exporter.export(output_dir=output_dir, zip_path=zip_path)

    assert result.passed, f"Overleaf export validation errors: {result.errors}"
    assert result.n_figures == 8

    # Core Overleaf source & compiled deliverables exist
    for rel in (
        "main.tex",
        "main_marked.tex",
        "response_to_reviewers.tex",
        "response_to_reviewers.md",
        "references.bib",
        "main.pdf",
        "main_marked.pdf",
        "response_to_reviewers.pdf",
        "README.md",
        "DATA_CODE_AVAILABILITY.md",
        ".gitignore",
    ):
        assert (output_dir / rel).is_file(), f"Missing exported file: {rel}"

    # Unreferenced legacy figure is excluded
    exported_figs = sorted(p.name for p in (output_dir / "figures").glob("*.pdf"))
    assert len(exported_figs) == 8
    assert "jetson_resource_measurements.pdf" not in exported_figs

    # Availability doc clearly distinguishes code vs. data repos
    avail = (output_dir / "DATA_CODE_AVAILABILITY.md").read_text(encoding="utf-8")
    assert "fault-converters-code" in avail
    assert "fault-converters-data" in avail
    assert "dataset_01_run_06_corrected" in avail

    # ZIP archive is directly uploadable to Overleaf without .git or aux artifacts
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert "main.tex" in names
    assert "main_marked.tex" in names
    assert "response_to_reviewers.tex" in names
    assert "references.bib" in names
    assert any(n.startswith("figures/") and n.endswith(".pdf") for n in names)
    assert not any(n.startswith(".git/") or "/.git/" in n for n in names)
