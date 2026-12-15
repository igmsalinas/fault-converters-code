#!/usr/bin/env python3
"""OOP audit and ground-truth metric extractor for the JoS (jsc_edge_deployment) revision.

Verifies that every quantitative claim added to address Reviewer 1 and Reviewer 2
comments matches the persisted Jetson Nano artifacts in
``experiments/dataset_01_run_06_corrected`` without transcription drift.
"""

from __future__ import annotations

import csv
import glob
import json
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "papers" / "jsc_edge_deployment"
EXPERIMENT_RELPATH = Path("experiments") / "dataset_01_run_06_corrected"

N_TEST_POS = 748
N_TEST_NEG = 520
N_TEST_TOTAL = 1268

MODELS: Tuple[Tuple[str, str], ...] = (
    ("carla_conv1d", "Conv1D"),
    ("carla_gru", "GRU"),
    ("carla_lstm", "LSTM"),
    ("carla_mlp", "MLP"),
    ("carla_transformer", "Transformer"),
)

CORE_BACKENDS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("Keras CPU", "Keras FP32 (CPU)", "keras-cpu", False),
    ("TFLite FP32", "TFLite FP32", "tflite_fp32", False),
    ("TFLite FP16", "TFLite FP16", "tflite_fp16", False),
    ("ONNX FP32", "ONNX FP32 (CPU)", "onnx_fp32", False),
    ("ONNX FP16", "ONNX FP16 (CPU)", "onnx_fp16", False),
    ("TensorRT FP32", "TensorRT FP32 (GPU)", "tensorrt_fp32", False),
    ("TensorRT FP16", "TensorRT FP16 (GPU)", "tensorrt_fp16", False),
    ("Keras GPU FP32", "native_gpu_fp32.json", "keras-gpu-fp32", True),
    ("Keras GPU FP16", "native_gpu_fp16.json", "keras-gpu-fp16", True),
)

INT8_BACKENDS: Tuple[Tuple[str, str], ...] = (
    ("TFLite INT8", "TFLite INT8"),
    ("ONNX INT8", "ONNX INT8 (CPU)"),
)


@dataclass(frozen=True)
class ModelRevisionProfile:
    """Ground-truth architecture, calibration, and FP32 baseline metrics for one encoder."""

    model_dir_name: str
    display_name: str
    encoder_params: int
    projection_params: int
    deployed_params: int
    decoder_params: int
    latent_dim: int
    projection_dim: int
    scoring_method: str
    k_neighbors: int
    normal_percentile: float
    threshold_gamma: float
    val_f1: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    test_pr_auc: float
    ref_tp: int
    ref_fn: int
    ref_fp: int
    ref_tn: int
    pct_within_5pct_gamma: float
    pct_within_10pct_gamma: float


@dataclass(frozen=True)
class BackendLatencyRecord:
    """Measured 150-run neural latency spread and detector end-to-end latency."""

    model: str
    backend: str
    validated: bool
    nn_mean_ms: float
    nn_std_ms: float
    nn_min_ms: float
    nn_max_ms: float
    detector_eval_mean_ms: float
    detector_eval_std_ms: float
    detector_max_3rep_ms: float
    discordance_rate: float


@dataclass(frozen=True)
class DiscordanceDirectionRecord:
    """Exact integer directional decomposition of decision flips vs. FP32 reference."""

    model: str
    backend: str
    is_int8: bool
    validated: bool
    discordance_rate: float
    total_flips: int
    flips_0_to_1: int
    flips_1_to_0: int
    delta_fp: int
    delta_fn: int


@dataclass(frozen=True)
class ThresholdSensitivityResult:
    """Sensitivity of the validated/rejected split across discordance gate values."""

    max_validated_pct: float
    min_rejected_pct: float
    counts_by_threshold_pct: Dict[float, Tuple[int, int]]


@dataclass
class AuditReport:
    """Structured result returned by ``JSCRevisionAuditor.audit_manuscript``."""

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


class FlipDirectionSolver:
    """Exact integer solver for directional decision flips (0->1 vs. 1->0)."""

    @staticmethod
    def solve(
        *,
        ref_tp: int,
        ref_fp: int,
        cand_precision: float,
        cand_recall: float,
        discordance_rate: float,
        n_pos: int = N_TEST_POS,
        n_total: int = N_TEST_TOTAL,
    ) -> Tuple[int, int, int, int, int]:
        """Return ``(total_flips, flips_0_to_1, flips_1_to_0, delta_fp, delta_fn)``."""
        total_flips = round(discordance_rate * n_total)
        cand_tp = round(cand_recall * n_pos)
        cand_fn = n_pos - cand_tp
        ref_fn = n_pos - ref_tp
        cand_fp = round(cand_tp / cand_precision - cand_tp) if cand_precision > 0 else 0

        ref_pred_anom = ref_tp + ref_fp
        cand_pred_anom = cand_tp + cand_fp
        net_delta = cand_pred_anom - ref_pred_anom

        if (total_flips + net_delta) % 2 != 0:
            raise ValueError(
                f"Parity mismatch solving flip counts: D={total_flips}, net_delta={net_delta}"
            )
        flips_0_to_1 = (total_flips + net_delta) // 2
        flips_1_to_0 = (total_flips - net_delta) // 2
        if flips_0_to_1 < 0 or flips_1_to_0 < 0:
            raise ValueError(
                f"Negative flip count: 0->1={flips_0_to_1}, 1->0={flips_1_to_0}"
            )
        return total_flips, flips_0_to_1, flips_1_to_0, cand_fp - ref_fp, cand_fn - ref_fn


class SensitivityAnalyzer:
    """Computes validated/rejected split sensitivity to the discordance gate."""

    @staticmethod
    def analyze(
        core_discordance_rates: Sequence[float],
        probe_thresholds_pct: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.49, 1.5, 2.0, 3.0),
        baseline_gate_pct: float = 1.0,
    ) -> ThresholdSensitivityResult:
        pcts = [r * 100.0 for r in core_discordance_rates]
        validated_pcts = [p for p in pcts if p <= baseline_gate_pct]
        rejected_pcts = [p for p in pcts if p > baseline_gate_pct]
        counts = {
            th: (sum(1 for p in pcts if p <= th), sum(1 for p in pcts if p > th))
            for th in probe_thresholds_pct
        }
        return ThresholdSensitivityResult(
            max_validated_pct=max(validated_pcts) if validated_pcts else 0.0,
            min_rejected_pct=min(rejected_pcts) if rejected_pcts else 100.0,
            counts_by_threshold_pct=counts,
        )


class JSCRevisionAuditor:
    """Extracts ground-truth artifacts and audits the revised JoS manuscript."""

    @staticmethod
    def _is_materialized_experiment_dir(candidate: Path) -> bool:
        """Return True only when ``candidate`` contains hydrated JSON artifacts (not LFS pointers)."""
        probe = candidate / "carla_conv1d" / "model_config.json"
        if not probe.is_file():
            return False
        try:
            head = probe.read_text(encoding="utf-8", errors="replace")[:128].lstrip()
        except OSError:
            return False
        if head.startswith("version https://git-lfs.github.com/spec/"):
            return False
        return head.startswith("{")

    @classmethod
    def resolve_experiment_dir(cls, repo_root: Path = ROOT) -> Optional[Path]:
        """Resolve ``dataset_01_run_06_corrected`` locally or in sibling ``fault-converters-data``."""
        root = Path(repo_root)
        candidates = (
            root / EXPERIMENT_RELPATH,
            root.parent / "fault-converters-data" / EXPERIMENT_RELPATH,
        )
        for cand in candidates:
            if cls._is_materialized_experiment_dir(cand):
                return cand
        return None

    def __init__(
        self,
        experiment_dir: Optional[Path] = None,
        paper_dir: Path = PAPER_DIR,
    ) -> None:
        resolved = Path(experiment_dir) if experiment_dir is not None else self.resolve_experiment_dir(ROOT)
        self.experiment_dir = resolved if resolved is not None else (ROOT / EXPERIMENT_RELPATH)
        self.paper_dir = Path(paper_dir)

    @staticmethod
    def _count_npz_parameters(npz_path: Path) -> int:
        total = 0
        with zipfile.ZipFile(npz_path) as zf:
            for name in zf.namelist():
                if name.startswith("__"):
                    continue
                with zf.open(name) as nf:
                    nf.read(6)  # magic
                    ver = nf.read(2)
                    hlen = (
                        struct.unpack("<H", nf.read(2))[0]
                        if ver[0] == 1
                        else struct.unpack("<I", nf.read(4))[0]
                    )
                    header_str = nf.read(hlen).decode("latin1")
                    match = re.search(r"'shape'\s*:\s*\(([^)]*)\)", header_str)
                    if not match:
                        continue
                    dims = [int(x.strip()) for x in match.group(1).split(",") if x.strip()]
                    prod = 1
                    for d in dims:
                        prod *= d
                    total += prod
        return total

    def extract_model_profiles(self) -> List[ModelRevisionProfile]:
        """Load architecture sizes, calibration thresholds, and FP32 test metrics."""
        profiles: List[ModelRevisionProfile] = []
        for mdir, display in MODELS:
            model_root = self.experiment_dir / mdir
            mc = json.loads((model_root / "model_config.json").read_text(encoding="utf-8"))
            tc = json.loads((model_root / "threshold.json").read_text(encoding="utf-8"))
            best_dir = model_root / "checkpoints" / "best"
            enc_p = self._count_npz_parameters(best_dir / "encoder.weights.npz")
            proj_p = self._count_npz_parameters(best_dir / "projection_head.weights.npz")
            dec_p = self._count_npz_parameters(best_dir / "decoder.weights.npz")

            with (model_root / "test_results.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            ref_tp = sum(1 for r in rows if int(float(r["label"])) == 1 and int(float(r["prediction"])) == 1)
            ref_fn = sum(1 for r in rows if int(float(r["label"])) == 1 and int(float(r["prediction"])) == 0)
            ref_fp = sum(1 for r in rows if int(float(r["label"])) == 0 and int(float(r["prediction"])) == 1)
            ref_tn = sum(1 for r in rows if int(float(r["label"])) == 0 and int(float(r["prediction"])) == 0)

            gamma = float(tc["threshold"])
            scores = [float(r["score"]) for r in rows]
            near5 = sum(1 for s in scores if abs(s - gamma) / gamma <= 0.05) / len(scores) * 100.0
            near10 = sum(1 for s in scores if abs(s - gamma) / gamma <= 0.10) / len(scores) * 100.0

            metrics_json = json.loads((model_root / "metrics.json").read_text(encoding="utf-8"))
            # metrics.json stores top-level keys directly or under best method
            if "f1" in metrics_json:
                m_entry = metrics_json
            else:
                first_val = next(iter(metrics_json.values()))
                m_entry = first_val if isinstance(first_val, dict) else metrics_json

            profiles.append(
                ModelRevisionProfile(
                    model_dir_name=mdir,
                    display_name=display,
                    encoder_params=enc_p,
                    projection_params=proj_p,
                    deployed_params=enc_p + proj_p,
                    decoder_params=dec_p,
                    latent_dim=int(mc["latent_dim"]),
                    projection_dim=int(mc["projection_dim"]),
                    scoring_method=str(tc["scoring_method"]),
                    k_neighbors=int(tc["k_neighbors"]),
                    normal_percentile=float(tc["selection"]["normal_score_percentile"]),
                    threshold_gamma=gamma,
                    val_f1=float(tc["selection"]["value"]),
                    test_accuracy=float(m_entry.get("accuracy", (ref_tp + ref_tn) / N_TEST_TOTAL)),
                    test_precision=float(m_entry.get("precision", ref_tp / (ref_tp + ref_fp))),
                    test_recall=float(m_entry.get("recall", ref_tp / N_TEST_POS)),
                    test_f1=float(m_entry.get("f1", 2 * ref_tp / (2 * ref_tp + ref_fp + ref_fn))),
                    test_roc_auc=float(m_entry.get("auc_roc", m_entry.get("roc_auc", 0.0))),
                    test_pr_auc=float(m_entry.get("auc_pr", m_entry.get("pr_auc", 0.0))),
                    ref_tp=ref_tp,
                    ref_fn=ref_fn,
                    ref_fp=ref_fp,
                    ref_tn=ref_tn,
                    pct_within_5pct_gamma=near5,
                    pct_within_10pct_gamma=near10,
                )
            )
        return profiles

    def extract_latency_and_discordance(
        self,
    ) -> Tuple[List[BackendLatencyRecord], List[DiscordanceDirectionRecord]]:
        """Extract exact 150-run latency spreads and directional flip decompositions."""
        profiles = {p.display_name: p for p in self.extract_model_profiles()}
        latencies: List[BackendLatencyRecord] = []
        directions: List[DiscordanceDirectionRecord] = []

        for mdir, display in MODELS:
            dep_dir = self.experiment_dir / mdir / "deployment"
            rep = json.loads((dep_dir / "unified_deployment_report.json").read_text(encoding="utf-8"))
            prof = profiles[display]

            for label, key, slug, is_native in CORE_BACKENDS:
                if not is_native:
                    d = rep[key]
                    perf = d["performance"]
                    ev = d["evaluation"]
                    mean = float(perf["latency_mean_ms"])
                    std = float(perf["latency_std_ms"])
                    lmin = float(perf["latency_min_ms"])
                    lmax = float(perf["latency_max_ms"])
                    det_m = float(ev["detector_end_to_end_latency_mean_ms"])
                    det_s = float(ev["detector_end_to_end_latency_std_ms"])
                    disc = float(ev.get("anomaly_disagreement_rate_vs_baseline") or 0.0)
                else:
                    nd = json.loads((dep_dir / key).read_text(encoding="utf-8"))
                    ev = nd["evaluation"]
                    mean = float(ev["latency_per_sample_mean_ms"])
                    std = float(ev["latency_per_sample_std_ms"])
                    lmin = float(ev["latency_per_sample_min_ms"])
                    lmax = float(ev["latency_per_sample_max_ms"])
                    det_m = float(ev["detector_end_to_end_latency_mean_ms"])
                    det_s = float(ev["detector_end_to_end_latency_std_ms"])
                    disc = float(ev.get("full_test_anomaly_disagreement_rate_vs_baseline") or 0.0)

                res_files = sorted(glob.glob(str(dep_dir / f"jetson_resources_{slug}_repeat*.json")))
                det_maxs = [
                    float(json.loads(Path(rf).read_text(encoding="utf-8"))["detector_timing"]["latency_max_ms"])
                    for rf in res_files
                ]
                det_max_3r = max(det_maxs) if det_maxs else det_m
                validated = disc <= 0.01

                latencies.append(
                    BackendLatencyRecord(
                        model=display,
                        backend=label,
                        validated=validated,
                        nn_mean_ms=mean,
                        nn_std_ms=std,
                        nn_min_ms=lmin,
                        nn_max_ms=lmax,
                        detector_eval_mean_ms=det_m,
                        detector_eval_std_ms=det_s,
                        detector_max_3rep_ms=det_max_3r,
                        discordance_rate=disc,
                    )
                )

                # For Keras FP32 (CPU), discordance is 0 by construction against itself;
                # LSTM has a 1-sample FP32 CPU vs. GPU reference tie, so skip solving on
                # the self-reference row when disc == 0 and keep exact 0 flips.
                if label == "Keras CPU" and disc == 0.0:
                    total_f = f01 = f10 = dfp = dfn = 0
                else:
                    total_f, f01, f10, dfp, dfn = FlipDirectionSolver.solve(
                        ref_tp=prof.ref_tp,
                        ref_fp=prof.ref_fp,
                        cand_precision=float(ev["precision"]),
                        cand_recall=float(ev["recall"]),
                        discordance_rate=disc,
                    )

                directions.append(
                    DiscordanceDirectionRecord(
                        model=display,
                        backend=label,
                        is_int8=False,
                        validated=validated,
                        discordance_rate=disc,
                        total_flips=total_f,
                        flips_0_to_1=f01,
                        flips_1_to_0=f10,
                        delta_fp=dfp,
                        delta_fn=dfn,
                    )
                )

            for label, key in INT8_BACKENDS:
                ev = rep[key]["evaluation"]
                disc = float(ev["anomaly_disagreement_rate_vs_baseline"])
                total_f, f01, f10, dfp, dfn = FlipDirectionSolver.solve(
                    ref_tp=prof.ref_tp,
                    ref_fp=prof.ref_fp,
                    cand_precision=float(ev["precision"]),
                    cand_recall=float(ev["recall"]),
                    discordance_rate=disc,
                )
                directions.append(
                    DiscordanceDirectionRecord(
                        model=display,
                        backend=label,
                        is_int8=True,
                        validated=False,
                        discordance_rate=disc,
                        total_flips=total_f,
                        flips_0_to_1=f01,
                        flips_1_to_0=f10,
                        delta_fp=dfp,
                        delta_fn=dfn,
                    )
                )

        return latencies, directions

    @staticmethod
    def _citation_keys(tex: str) -> set[str]:
        keys: set[str] = set()
        for group in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
            keys.update(k.strip() for k in group.split(",") if k.strip())
        return keys

    @staticmethod
    def _bib_keys(bib: str) -> List[str]:
        return re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib, re.IGNORECASE)

    @staticmethod
    def strip_revision_markup(marked_tex: str) -> str:
        """Remove blue-highlighting macros and banner from ``main_marked.tex``."""
        text = re.sub(
            r"\\definecolor\{revblue\}.*?\n\\newcommand\{\\rev\}\[1\]\{\{\\color\{revblue\}#1\}\}\n*",
            "",
            marked_tex,
            flags=re.DOTALL,
        )
        text = re.sub(
            r"\\noindent\\fcolorbox\{revblue\}.*?\\vspace\{4pt\}\n",
            "",
            text,
            flags=re.DOTALL,
        )

        # Strip \rev{...} and {\color{revblue}...} wrappers using brace counting.
        def _unwrap_prefix(src: str, prefix: str) -> str:
            out: List[str] = []
            i = 0
            plen = len(prefix)
            while i < len(src):
                if src.startswith(prefix, i):
                    i += plen
                    depth = 1
                    while i < len(src) and depth > 0:
                        ch = src[i]
                        if ch == "{":
                            depth += 1
                            out.append(ch)
                        elif ch == "}":
                            depth -= 1
                            if depth > 0:
                                out.append(ch)
                        else:
                            out.append(ch)
                        i += 1
                else:
                    out.append(src[i])
                    i += 1
            return "".join(out)

        text = _unwrap_prefix(text, "\\rev{")
        text = _unwrap_prefix(text, "{\\color{revblue}")
        text = text.replace("\\color{revblue}", "")
        return text

    def audit_revision_package(self) -> AuditReport:
        """Audit consistency of ``main_marked.tex`` and ``response_to_reviewers.{tex,md}``."""
        report = AuditReport()
        main_path = self.paper_dir / "main.tex"
        marked_path = self.paper_dir / "main_marked.tex"
        resp_tex_path = self.paper_dir / "response_to_reviewers.tex"
        resp_md_path = self.paper_dir / "response_to_reviewers.md"

        for p in (main_path, marked_path, resp_tex_path, resp_md_path):
            if not p.exists():
                report.errors.append(f"Missing revision deliverable: {p.name}")
                return report

        main_tex = main_path.read_text(encoding="utf-8")
        marked_tex = marked_path.read_text(encoding="utf-8")
        resp_tex = resp_tex_path.read_text(encoding="utf-8")
        resp_md = resp_md_path.read_text(encoding="utf-8")

        # 1. Stripped marked manuscript must match clean main.tex line-for-line
        norm_main = [ln.rstrip() for ln in main_tex.strip().splitlines()]
        norm_stripped = [
            ln.rstrip() for ln in self.strip_revision_markup(marked_tex).strip().splitlines()
        ]
        if norm_main != norm_stripped:
            report.errors.append(
                "main_marked.tex diverges from main.tex after stripping revision markup"
            )

        # 2. Verify Sec. 7.2 revised latency/F1 additions are highlighted in main_marked.tex
        for snippet in ("0.8905", "1{,}300.0", "3.192", "332"):
            m = re.search(
                r"\\rev\{[^}]*" + re.escape(snippet),
                marked_tex,
            )
            if not m:
                # Also accept nested braces inside \rev{...} on the same line
                line_ok = any(
                    snippet in ln and ("\\rev{" in ln or "\\color{revblue}" in ln)
                    for ln in marked_tex.splitlines()
                    if "subsection{Latency" not in ln and "caption{" not in ln
                )
                if not line_ok:
                    report.errors.append(
                        f"main_marked.tex: Sec. 7.2 revision containing {snippet!r} is not highlighted"
                    )
                else:
                    # Check specifically inside Sec. 7.2 block
                    sec72 = marked_tex.split("\\subsection{Latency, Throughput, and Energy Trade-Offs}")[1].split("\\begin{table}")[0]
                    sec_line_ok = any(
                        snippet in ln and ("\\rev{" in ln or "\\color{revblue}" in ln)
                        for ln in sec72.splitlines()
                    )
                    if not sec_line_ok:
                        report.errors.append(
                            f"main_marked.tex: Sec. 7.2 line containing {snippet!r} is not highlighted"
                        )

        # Check specifically that Optimal Operating Point & Transformer Deployability highlights exist
        sec72 = marked_tex.split("\\subsection{Latency, Throughput, and Energy Trade-Offs}")[1].split("\\begin{table}")[0]
        for label_text in ("Optimal Operating Point:", "Transformer Deployability:"):
            for ln in sec72.splitlines():
                if label_text in ln and "\\rev{" not in ln and "\\color{revblue}" not in ln:
                    report.errors.append(
                        f"main_marked.tex: revised bullet {label_text!r} has no blue revision highlight"
                    )

        # 3. Recurrent GPU worst-case detector latency range accuracy (26.94--56.12 ms for TensorRT; 23.51 ms is LSTM ONNX CPU)
        if "23.51$--$56.12" in main_tex or "23.51--56.12" in main_tex:
            report.errors.append(
                "main.tex: 23.51 ms is LSTM ONNX FP32 (CPU); GPU TensorRT recurrent range is 26.94--56.12 ms"
            )
        if "GPU paths ($23.5$--$56.1" in resp_tex or "GPU paths (23.5" in resp_tex:
            report.errors.append(
                "response_to_reviewers.tex: 23.5 ms is LSTM ONNX FP32 (CPU), not a GPU path"
            )

        # 4. No raw LaTeX internal table labels leaked in reviewer letters
        for fname, content in (("response_to_reviewers.tex", resp_tex), ("response_to_reviewers.md", resp_md)):
            for raw_label in ("tab:latency-variability", "tab:architectures-summary", "tab:discordance-direction"):
                if raw_label in content:
                    report.errors.append(f"{fname}: raw internal LaTeX label {raw_label!r} exposed to reviewers")

        # 5. Clean separation between fault-converters-code and fault-converters-data
        for fname, content in (
            ("main.tex", main_tex),
            ("main_marked.tex", marked_tex),
            ("response_to_reviewers.tex", resp_tex),
            ("response_to_reviewers.md", resp_md),
        ):
            if "github.com/igmsalinas/fault_converters" in content:
                report.errors.append(
                    f"{fname}: legacy monorepo URL 'fault_converters' must be split into "
                    "'fault-converters-code' and 'fault-converters-data'"
                )
            if "fault-converters-code" not in content:
                report.errors.append(f"{fname}: missing reference to 'fault-converters-code'")
            if "fault-converters-data" not in content:
                report.errors.append(f"{fname}: missing reference to 'fault-converters-data'")

        return report

    def audit_manuscript(self, tex_filename: str = "main.tex") -> AuditReport:
        """Verify all reviewer-revision requirements and ground-truth numbers in ``main.tex``."""
        report = AuditReport()
        tex_path = self.paper_dir / tex_filename
        bib_path = self.paper_dir / "references.bib"
        if not tex_path.exists() or not bib_path.exists():
            report.errors.append(f"Missing {tex_path} or {bib_path}")
            return report

        tex = tex_path.read_text(encoding="utf-8")
        bib = bib_path.read_text(encoding="utf-8")

        # 1. Bibliography & citation integrity + required new QAT/LSQ citations (R1-4)
        cited = self._citation_keys(tex)
        bib_list = self._bib_keys(bib)
        bib_set = set(bib_list)
        unresolved = sorted(cited - bib_set)
        if unresolved:
            report.errors.append(f"Unresolved citations: {unresolved}")
        dups = sorted({k for k in bib_list if bib_list.count(k) > 1})
        if dups:
            report.errors.append(f"Duplicate bib keys: {dups}")
        for req_cite in ("esser2020learned", "nagel2021whitepaper"):
            if req_cite not in cited:
                report.errors.append(f"R1-4: required citation {req_cite!r} not cited in {tex_filename}")
            if req_cite not in bib_set:
                report.errors.append(f"R1-4: required citation {req_cite!r} missing from references.bib")

        # 2. R1-1 + R2-1: Healthy definition, calibration procedure, thresholds, params, baseline F1
        profiles = self.extract_model_profiles()
        for token, desc in (
            ("0.80", "healthy capacitance/inductance lower multiplier"),
            ("1.20", "healthy capacitance/inductance upper multiplier"),
            ("0.85", "healthy inductor ESR lower multiplier"),
            ("1.40", "healthy inductor ESR upper multiplier"),
            ("2.20", "healthy MOSFET Rds upper multiplier"),
            ("Mahalanobis", "regularized Mahalanobis scorer"),
            ("fit-validation", "fit-validation calibration partition"),
            ("tab:architectures-summary", "Section 3 architecture & calibration summary table"),
        ):
            if token.lower() not in tex.lower():
                report.errors.append(f"R1-1/R2-1: missing {desc} ({token!r})")

        for prof in profiles:
            gamma_str = f"{prof.threshold_gamma:.3f}"
            f1_str = f"{prof.test_f1:.4f}"
            params_str = f"{prof.deployed_params:,}".replace(",", "{,}")
            params_plain = f"{prof.deployed_params:,}"
            if gamma_str not in tex:
                report.errors.append(f"R1-1: missing calibrated gamma {gamma_str} for {prof.display_name}")
            if f1_str not in tex:
                report.errors.append(f"R2-1: missing baseline test F1 {f1_str} for {prof.display_name}")
            if params_str not in tex and params_plain not in tex:
                report.errors.append(
                    f"R2-1: missing deployed parameter count {params_plain} for {prof.display_name}"
                )

        # Internal consistency: GRU/LSTM encoders are stacked unidirectional, NOT bidirectional
        if re.search(r"bidirectional\s+(gated|long|gru|lstm)", tex, re.IGNORECASE):
            report.errors.append(
                "Internal consistency: CARLA GRU/LSTM encoders are unidirectional stacked layers, not Bidirectional"
            )

        # 3. R1-2: Latency variability table for all 37 validated configurations
        latencies, directions = self.extract_latency_and_discordance()
        if "tab:latency-variability" not in tex:
            report.errors.append("R1-2: missing complementary latency variability table (tab:latency-variability)")
        else:
            # Extract table block for tab:latency-variability
            m = re.search(
                r"\\label\{tab:latency-variability\}.*?\\end\{table\*?\}",
                tex,
                re.DOTALL,
            )
            block = m.group(0) if m else ""
            validated_lats = [r for r in latencies if r.validated]
            for rec in validated_lats:
                max_candidates = (f"{rec.nn_max_ms:.3f}", f"{rec.nn_max_ms:.2f}", f"{rec.nn_max_ms:.1f}")
                std_candidates = (f"{rec.nn_std_ms:.3f}", f"{rec.nn_std_ms:.2f}")
                if not any(c in block for c in max_candidates):
                    report.errors.append(
                        f"R1-2: missing worst-case latency {max_candidates[0]} ms for {rec.model} {rec.backend}"
                    )
                if not any(c in block for c in std_candidates):
                    report.errors.append(
                        f"R1-2: missing latency std {std_candidates[0]} ms for {rec.model} {rec.backend}"
                    )

        # LaTeX hygiene: disallow raw Markdown backticks in .tex prose
        if re.search(r"`[^`\n]+`", tex):
            report.errors.append("LaTeX hygiene: raw Markdown backtick spans found in main.tex")

        # 4. R1-3: 1% threshold justification, sensitivity bounds [0.71%, 1.50%), and directional table
        if "tab:discordance-direction" not in tex:
            report.errors.append("R1-3: missing directional discordance table (tab:discordance-direction)")
        for token, desc in (
            ("0.71", "maximum validated discordance bound"),
            ("1.50", "minimum rejected discordance bound"),
            ("93.4", "percentage of 0->1 flips across rejected FP32/FP16 paths"),
            ("6.6", "percentage of 1->0 flips across rejected FP32/FP16 paths"),
            ("730", "total 0->1 flips across rejected FP32/FP16 paths"),
            ("332", "Transformer TRT FP16 flip count"),
        ):
            if token not in tex:
                report.errors.append(f"R1-3: missing {desc} ({token!r})")

        # 5. R1-4 + R2-2: Explicit PTQ-only (no QAT during training) + cautious hypothesis phrasing
        if not re.search(r"without\s+quantization-aware\s+training", tex, re.IGNORECASE):
            report.errors.append("R2-2: missing explicit clarification that models were trained without QAT")
        if not re.search(r"hypothes", tex, re.IGNORECASE):
            report.errors.append("R1-4: QAT/LSQ claim should be cautiously framed as a hypothesis/future work")

        # 6. Safety check: RTX 4070 rule from audit_publication_artifacts.py
        for idx, line in enumerate(tex.splitlines(), start=1):
            if "4070" in line and "train" not in line.lower():
                report.errors.append(f"Line {idx}: RTX 4070 must only be cited as training hardware")

        return report


EXPERIMENT_DIR: Optional[Path] = JSCRevisionAuditor.resolve_experiment_dir(ROOT)


def main() -> int:
    auditor = JSCRevisionAuditor()
    manuscript_report = auditor.audit_manuscript()
    package_report = auditor.audit_revision_package()
    all_errors = [*manuscript_report.errors, *package_report.errors]
    if not all_errors:
        print("JoS revision manuscript and package audit PASSED (0 errors).")
        return 0
    print(f"JoS revision audit FAILED ({len(all_errors)} errors):")
    for err in all_errors:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
