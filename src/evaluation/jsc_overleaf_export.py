"""OOP exporter for building a standalone Overleaf revision project for the JoS manuscript."""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from src.evaluation.overleaf_export import validate_overleaf_project


CODE_REPO_URL = "https://github.com/igmsalinas/fault-converters-code"
DATA_REPO_URL = "https://github.com/igmsalinas/fault-converters-data"


@dataclass(frozen=True)
class JSCOverleafExportResult:
    """Structured summary of an exported JoS Overleaf revision bundle."""

    output_dir: Path
    zip_path: Optional[Path]
    n_figures: int
    copied_files: Tuple[str, ...]
    errors: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


class JSCOverleafExporter:
    """Builds and validates an Overleaf-ready standalone revision project for JoS."""

    CORE_FILES: Tuple[str, ...] = (
        "main.tex",
        "main_marked.tex",
        "response_to_reviewers.tex",
        "response_to_reviewers.md",
        "references.bib",
        "main.pdf",
        "main_marked.pdf",
        "response_to_reviewers.pdf",
    )

    ZIP_EXCLUDE_PREFIXES: Tuple[str, ...] = (".git/", "__pycache__/")
    ZIP_EXCLUDE_SUFFIXES: Tuple[str, ...] = (".aux", ".bbl", ".blg", ".log", ".out", ".fls", ".fdb_latexmk")

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = Path(source_dir)

    @staticmethod
    def extract_referenced_figures(tex_text: str) -> List[str]:
        """Return deduplicated figure filenames referenced via ``\\includegraphics``."""
        seen: List[str] = []
        for match in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text):
            name = Path(match).name
            if name not in seen:
                seen.append(name)
        return seen

    @staticmethod
    def _build_gitignore() -> str:
        return "\n".join(
            [
                "*.aux",
                "*.bbl",
                "*.blg",
                "*.fdb_latexmk",
                "*.fls",
                "*.log",
                "*.out",
                "*.synctex.gz",
                "*.toc",
                "",
            ]
        )

    @staticmethod
    def _build_readme() -> str:
        return "\n".join(
            [
                "# Validated TensorRT Optimization of Self-Supervised Power-Converter Anomaly Detectors on Jetson Nano",
                "",
                "Standalone Overleaf revision project for *The Journal of Supercomputing* (`jsc_edge_deployment`).",
                "",
                "## Included Documents",
                "",
                "- `main.tex` / `main.pdf`: Clean revised manuscript (22 pages).",
                "- `main_marked.tex` / `main_marked.pdf`: Revision-highlighted manuscript with all reviewer-driven additions and edits in blue (22 pages).",
                "- `response_to_reviewers.tex` / `response_to_reviewers.pdf` / `response_to_reviewers.md`: Point-by-point response letter to the Editor, Reviewer 1, and Reviewer 2 (5 pages).",
                "- `references.bib`: Complete verified BibTeX bibliography (31 references).",
                "- `figures/`: The 8 vector PDF figures referenced in the manuscript.",
                "- `DATA_CODE_AVAILABILITY.md`: Separation between the open-source code repository and the Git LFS data/artifact archive.",
                "",
                "## Compiling in Overleaf",
                "",
                "1. Upload the accompanying `.zip` archive via **New Project -> Upload Project** (or link this Git repository directly in Overleaf).",
                "2. Select `pdfLaTeX` (or `XeLaTeX` / `tectonic`) as the compiler.",
                "3. Choose the main document in Overleaf settings:",
                "   - `main.tex` for the clean revised manuscript,",
                "   - `main_marked.tex` for the blue-highlighted diff PDF,",
                "   - `response_to_reviewers.tex` for the formal response letter PDF.",
                "",
                "## Companion Repositories",
                "",
                f"- **Code, benchmarking pipeline, and verification audits:** {CODE_REPO_URL}",
                f"- **Archived Jetson Nano logs, TensorRT engines, and checkpoints (Git LFS):** {DATA_REPO_URL}",
                "",
            ]
        )

    @staticmethod
    def _build_availability_doc() -> str:
        return "\n".join(
            [
                "# Data and Code Availability",
                "",
                "To keep source code lightweight while preserving full target-hardware provenance, the reproducibility package is split into two public repositories:",
                "",
                f"- **Code repository (`fault-converters-code`):** {CODE_REPO_URL}",
                "  Contains the Python framework (`src/`), Jetson Nano optimization and PMLib benchmarking scripts (`scripts/`), the JoS manuscript revision auditor (`scripts/audit_jsc_revision.py`), the unit test suite (`tests/evaluation/test_jsc_revision_audit.py`), and derived publication CSV summaries (`papers/results/`).",
                f"- **Data and artifact archive (`fault-converters-data`):** {DATA_REPO_URL}",
                "  Contains the archived Jetson Nano campaign (`experiments/dataset_01_run_06_corrected/`, tracked with Git LFS), including frozen FP32 checkpoints, serialized ONNX/TFLite models, compiled TensorRT execution plans, per-repetition PMLib power/memory/latency telemetry JSONs, and per-sample test predictions.",
                "",
                "## Reproducing the Manuscript Audit Locally",
                "",
                "Clone both repositories as siblings and hydrate the Dataset 01 corrected campaign:",
                "",
                "```sh",
                f"git clone {CODE_REPO_URL}.git",
                f"GIT_LFS_SKIP_SMUDGE=1 git clone {DATA_REPO_URL}.git",
                "cd fault-converters-data",
                "git lfs install --local",
                "git lfs pull --include='experiments/dataset_01_run_06_corrected/**'",
                "cd ../fault-converters-code",
                "uv sync --locked",
                "uv run --locked pytest tests/evaluation/test_jsc_revision_audit.py -q",
                "uv run --locked python scripts/audit_jsc_revision.py",
                "```",
                "",
            ]
        )

    def _validate_extra_tex(self, output_dir: Path, tex_name: str) -> List[str]:
        """Validate auxiliary standalone ``.tex`` files (``main_marked.tex``, ``response_to_reviewers.tex``)."""
        errors: List[str] = []
        path = output_dir / tex_name
        if not path.is_file():
            return [f"Missing {tex_name}"]
        content = path.read_text(encoding="utf-8")
        begins: dict[str, int] = {}
        ends: dict[str, int] = {}
        for env in re.findall(r"\\begin\{([^}]+)\}", content):
            begins[env] = begins.get(env, 0) + 1
        for env in re.findall(r"\\end\{([^}]+)\}", content):
            ends[env] = ends.get(env, 0) + 1
        for env in sorted(set(begins) | set(ends)):
            if begins.get(env, 0) != ends.get(env, 0):
                errors.append(
                    f"{tex_name}: unbalanced environment '{env}' "
                    f"({begins.get(env, 0)} vs {ends.get(env, 0)})"
                )
        for fig in self.extract_referenced_figures(content):
            if not (output_dir / "figures" / fig).is_file():
                errors.append(f"{tex_name}: missing referenced figure {fig}")
        return errors

    def _write_zip(self, output_dir: Path, zip_path: Path) -> None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(output_dir.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(output_dir).as_posix()
                if any(rel.startswith(pref) for pref in self.ZIP_EXCLUDE_PREFIXES):
                    continue
                if rel.endswith(self.ZIP_EXCLUDE_SUFFIXES):
                    continue
                zf.write(item, arcname=rel)

    def export(
        self,
        output_dir: Path,
        *,
        zip_path: Optional[Path] = None,
    ) -> JSCOverleafExportResult:
        """Export the JoS revision bundle to ``output_dir`` and optionally build ``zip_path``."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        figures_out = output_dir / "figures"
        figures_out.mkdir(parents=True, exist_ok=True)

        errors: List[str] = []
        copied: List[str] = []

        for filename in self.CORE_FILES:
            src = self.source_dir / filename
            if not src.is_file():
                errors.append(f"Missing source deliverable: {src}")
                continue
            dst = output_dir / filename
            shutil.copy2(src, dst)
            copied.append(filename)

        # Clean stale figures in output_dir/figures before copying referenced figures
        for stale in list(figures_out.glob("*.pdf")):
            stale.unlink()

        main_tex_path = self.source_dir / "main.tex"
        referenced_figs = (
            self.extract_referenced_figures(main_tex_path.read_text(encoding="utf-8"))
            if main_tex_path.is_file()
            else []
        )
        for fig_name in referenced_figs:
            src_fig = self.source_dir / "figures" / fig_name
            if not src_fig.is_file():
                errors.append(f"Missing referenced source figure: {src_fig}")
                continue
            shutil.copy2(src_fig, figures_out / fig_name)
            copied.append(f"figures/{fig_name}")

        # Write project metadata / Overleaf documentation
        (output_dir / ".gitignore").write_text(self._build_gitignore(), encoding="utf-8")
        (output_dir / "README.md").write_text(self._build_readme(), encoding="utf-8")
        (output_dir / "DATA_CODE_AVAILABILITY.md").write_text(
            self._build_availability_doc(), encoding="utf-8"
        )
        copied.extend([".gitignore", "README.md", "DATA_CODE_AVAILABILITY.md"])

        # Validate Overleaf standalone bundle
        errors.extend(validate_overleaf_project(output_dir))
        errors.extend(self._validate_extra_tex(output_dir, "main_marked.tex"))
        errors.extend(self._validate_extra_tex(output_dir, "response_to_reviewers.tex"))

        if zip_path is not None and not errors:
            self._write_zip(output_dir, Path(zip_path))

        return JSCOverleafExportResult(
            output_dir=output_dir,
            zip_path=Path(zip_path) if zip_path is not None else None,
            n_figures=len(referenced_figs),
            copied_files=tuple(copied),
            errors=errors,
        )
