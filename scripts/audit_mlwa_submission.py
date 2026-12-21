#!/usr/bin/env python3
"""Automated integrity and numerical consistency audit for the MLWA elsarticle submission."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "papers" / "results" / "mlwa_study_dataset02"
PAPER_DIR = (
    Path(os.environ["MLWA_PAPER_DIR"])
    if os.environ.get("MLWA_PAPER_DIR")
    else ROOT.parent / "variable-load-fra-paper"
)


def _strip_tex_for_wordcount(tex: str) -> str:
    body = tex.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    body = re.sub(r"%.*", "", body)
    body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{align\}.*?\\end\{align\}", " ", body, flags=re.S)
    # Keep inner prose of formatting macros (\textbf{...}, \emph{...}, \texttt{...})
    for _ in range(3):
        body = re.sub(r"\\(?:textbf|emph|textit|texttt|paragraph)\{([^}]*)\}", r" \1 ", body)
    body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", body)
    body = re.sub(r"[^A-Za-z0-9\-']+", " ", body)
    return body


def _section_words(tex: str, sec_label: str, next_label: str) -> int:
    start_m = re.search(rf"\\section\{{[^}}]+\}}\\label\{{{sec_label}\}}", tex)
    end_m = re.search(rf"\\section\*?\{{[^}}]+\}}(?:\\label\{{{next_label}\}})?", tex[start_m.end():]) if start_m else None
    if not start_m:
        return 0
    chunk = tex[start_m.end() : start_m.end() + end_m.start()] if end_m else tex[start_m.end():]
    return len(_strip_tex_for_wordcount(r"\begin{document}" + chunk + r"\end{document}").split())


def run_audit() -> List[str]:
    errors: List[str] = []
    tex_path = PAPER_DIR / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")

    # 1. Zero TODO placeholders
    todos = re.findall(r"%%TODO_[A-Z0-9_]+%%", tex)
    if todos:
        errors.append(f"Unresolved placeholders in main.tex: {todos}")

    # 2. All \input{tables/...} exist and contain no NaN/None
    for tab_rel in re.findall(r"\\input\{(tables/[^}]+)\}", tex):
        tpath = PAPER_DIR / tab_rel
        if not tpath.exists():
            errors.append(f"Missing LaTeX table: {tpath}")
            continue
        tcontent = tpath.read_text(encoding="utf-8")
        if re.search(r"\b(?:nan|NaN|inf|Inf)\b", tcontent):
            errors.append(f"Table {tab_rel} contains NaN/Inf")

    # 3. All \includegraphics{...} exist as PDF and PNG
    for fig_name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        fpath = PAPER_DIR / "figures" / fig_name
        if not fpath.exists():
            errors.append(f"Missing figure file: {fpath}")
        png_path = fpath.with_suffix(".png")
        if not png_path.exists():
            errors.append(f"Missing PNG preview: {png_path}")

    # Graphical abstract check
    for ext in (".pdf", ".png"):
        if not (PAPER_DIR / "figures" / f"graphical_abstract{ext}").exists():
            errors.append(f"Missing graphical_abstract{ext}")

    # 4. Highlights <= 85 chars
    hl_path = PAPER_DIR / "HIGHLIGHTS.md"
    if not hl_path.exists():
        errors.append("Missing HIGHLIGHTS.md")
    else:
        hl_lines = [l[2:] for l in hl_path.read_text(encoding="utf-8").splitlines() if l.startswith("- ")]
        if not (3 <= len(hl_lines) <= 5):
            errors.append(f"Expected 3-5 highlights, found {len(hl_lines)}")
        for i, hl in enumerate(hl_lines, 1):
            if len(hl) > 85:
                errors.append(f"Highlight {i} exceeds 85 chars ({len(hl)}): {hl}")

    # 5. All citations in \cite/\citet/\citep{...} exist in references.bib
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys = set()
    for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in group.split(","):
            cited_keys.add(k.strip())
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        errors.append(f"Missing BibTeX keys: {missing_bib}")

    # 5b. Guard against duplicated "Appendix Appendix A" in elsarticle
    if re.search(r"Appendix~\s*\\ref\{sec:appendix\}", tex):
        errors.append("Found 'Appendix~\\ref{sec:appendix}' which renders as 'Appendix Appendix A' in elsarticle")

    # 6. Spot-check headline numbers against persisted JSON artifacts
    abl = json.loads((RESULTS_DIR / "ablation_transformer_10seed_zero_label.json").read_text())
    bench = json.loads((RESULTS_DIR / "physical_residual_and_benchmark_full.json").read_text())
    ns = json.loads((RESULTS_DIR / "fra_noise_frozen_vs_recalibrated.json").read_text())
    pa = json.loads((RESULTS_DIR / "paired_ratio_audit_summary.json").read_text())
    ind = json.loads((RESULTS_DIR / "independent_cohort_eval.json").read_text())
    ho = json.loads((RESULTS_DIR / "unseen_load_holdout.json").read_text())

    ext = ho["scenarios"]["extrapolation_2p5_6p5"]["detectors"]
    interp = ho["scenarios"]["interpolation_excl_3p5_5p5"]["detectors"]

    checks = [
        ("SSA-TF F1", f"{abl['regimes']['tf_physics_ssa_fixed_load']['zero_p975_f1']['mean']:.4f}"),
        ("Heuristic F1", f"{abl['regimes']['tf_heuristic']['zero_p975_f1']['mean']:.4f}"),
        ("Ledoit-Wolf F1", f"{bench['detectors']['mahalanobis_lw']['zero_p975_f1']:.4f}"),
        ("SSA-res uniform F1", f"{bench['detectors']['ssa_residual_uniform']['zero_p975_f1']:.4f}"),
        ("SSA-res healthy_rms F1", f"{bench['detectors']['ssa_residual_healthy_rms']['zero_p975_f1']:.4f}"),
        ("TF frozen 0.15 dB F1", f"{ns['frozen']['carla_transformer_ssa']['0.15dB_0.75deg']['zero_p975_f1']['mean']:.4f}"),
        ("TF frozen 0.15 dB AP05", f"{ns['frozen']['carla_transformer_ssa']['0.15dB_0.75deg']['auc_pr_pi05']['mean']:.4f}"),
        ("SSA-res uniform 0.15 dB AP05", f"{ns['frozen']['ssa_residual_uniform']['0.15dB_0.75deg']['auc_pr_pi05']:.4f}"),
        ("Paired Cout=0.70 2ohm", f"{pa['cout070_nominal_psim'][0]['nom_ratio_rel_fault_l2']*100:.2f}"),
        ("Paired Cout=0.70 8ohm", f"{pa['cout070_nominal_psim'][2]['nom_ratio_rel_fault_l2']*100:.2f}"),
        ("Independent TF clean F1", f"{ind['clean_frozen']['carla_transformer_ssa']['inband_inrange']['f1_frozen']['mean']:.4f}"),
        ("Independent TF 0.15 dB recal F1", f"{ind['noisy015_recalibrated']['carla_transformer_ssa']['inband_inrange']['f1_frozen']['mean']:.4f}"),
        ("Independent SSA-unif clean F1", f"{ind['clean_frozen']['ssa_residual_uniform']['inband_inrange']['f1_frozen']:.4f}"),
        ("Holdout extrap TF clean AP05", f"{ext['carla_transformer_ssa']['unseen_clean']['auc_pr_pi05']['mean']:.4f}"),
        ("Holdout extrap TF noisy AP05", f"{ext['carla_transformer_ssa']['unseen_noisy015_recalibrated']['auc_pr_pi05']['mean']:.4f}"),
        ("Holdout extrap Heur clean AP05", f"{ext['carla_transformer_heuristic']['unseen_clean']['auc_pr_pi05']['mean']:.4f}"),
        ("Holdout interp TF clean AP05", f"{interp['carla_transformer_ssa']['unseen_clean']['auc_pr_pi05']['mean']:.4f}"),
        ("Holdout interp TF noisy AP05", f"{interp['carla_transformer_ssa']['unseen_noisy015_recalibrated']['auc_pr_pi05']['mean']:.4f}"),
        ("Holdout interp Heur clean AP05", f"{interp['carla_transformer_heuristic']['unseen_clean']['auc_pr_pi05']['mean']:.4f}"),
    ]
    # Headline numbers must appear verbatim in the prose or in a generated table.
    table_text = "".join(
        (PAPER_DIR / rel).read_text(encoding="utf-8")
        for rel in re.findall(r"\\input\{(tables/[^}]+)\}", tex)
        if (PAPER_DIR / rel).exists()
    )
    for label, val in checks:
        if val not in tex and val not in table_text:
            errors.append(f"Expected verified figure {label}={val} not found in main.tex or its tables")

    # 7. Reader-facing text must not leak code identifiers, folder names or seeds.
    clutter = re.compile(r"dataset\\?_0\d|\\texttt\{|p97\.5|healthy\\?_rms|SW\\?_Mosfet|seeds? 2000\d\d|psimapipy|\.tar\.gz")
    for name, text in [("main.tex", tex), ("tables", table_text)]:
        hits = sorted(set(m.group(0) for m in clutter.finditer(text)))
        if hits:
            errors.append(f"Code-style identifiers in {name}: {hits}")

    # Word count report
    total_w = len(_strip_tex_for_wordcount(tex).split())
    res_w = _section_words(tex, "sec:6", "sec:7")
    disc_w = _section_words(tex, "sec:7", "sec:8")
    print(f"Word count summary: total≈{total_w}, Results≈{res_w}, Discussion≈{disc_w}")
    print(f"Citations verified: {len(cited_keys)} unique keys (all in references.bib)")
    return errors


def main() -> None:
    errs = run_audit()
    if errs:
        print("AUDIT FAILED:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print("MLWA SUBMISSION AUDIT PASSED 100%.")


if __name__ == "__main__":
    main()
