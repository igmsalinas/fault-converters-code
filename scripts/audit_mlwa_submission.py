#!/usr/bin/env python3
"""Automated integrity and numerical consistency audit for the MLWA elsarticle submission."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS_DIR = ROOT / "papers" / "results" / "mlwa_study_dataset02"
PAPER_DIR = (
    Path(os.environ["MLWA_PAPER_DIR"])
    if os.environ.get("MLWA_PAPER_DIR")
    else ROOT.parent / "variable-load-fra-paper"
)


def _strip_tex_for_wordcount(tex: str) -> str:
    body = tex.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    body = re.sub(r"(?<!\\)%.*", "", body)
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


def check_tables_match_generator(paper_dir: Path) -> List[str]:
    """Regenerate every table in a temporary folder and require identical files.

    The generator is the only place where archived values are rounded, so a byte
    comparison verifies each printed cell, not only the headline numbers.
    """
    from scripts import generate_mlwa_submission_artifacts as gen

    errors: List[str] = []
    original_dir = gen.TAB_DIR
    with tempfile.TemporaryDirectory() as tmp:
        gen.TAB_DIR = Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                gen.build_all_tables()
        finally:
            gen.TAB_DIR = original_dir
        expected = {f.name: f.read_bytes() for f in Path(tmp).glob("*.tex")}
    present = {f.name: f.read_bytes() for f in (paper_dir / "tables").glob("*.tex")}
    for name in sorted(expected.keys() | present.keys()):
        if name not in present:
            errors.append(f"Generated table missing from the paper: {name}")
        elif name not in expected:
            errors.append(f"Paper table not produced by the generator: {name}")
        elif expected[name] != present[name]:
            errors.append(f"Table differs from the archived results: {name}")
    return errors


def expected_statements() -> List[Tuple[str, str, str]]:
    """Return (document, label, sentence fragment) triples built from archived results."""
    from scripts.generate_mlwa_submission_artifacts import _err, _load_independent_study, _load_noise_study, _pct, _score

    def load(name: str) -> Any:
        return json.loads((RESULTS_DIR / name).read_text())

    abl = load("ablation_transformer_10seed_zero_label.json")["regimes"]
    det = load("physical_residual_and_benchmark_full.json")["detectors"]
    ns = _load_noise_study()
    ind = _load_independent_study()
    ho = load("unseen_load_holdout.json")["scenarios"]
    checks = load("model_checks.json")
    lofo = load("lofo_transformer_ssa_fixed_5seed_summary.json")["modes"]
    control = load("matched_negative_control.json")["summary"]
    calibration = load("reserved_calibration.json")["summary"]["transformer"]
    main_cal, new_cal = calibration["benchmark"], calibration["new_units"]
    load_gap = new_cal["reserved"]["low_minus_high_load"]
    if min(new_cal["reserved"]["low_minus_high_by_split_pct"]) <= 0:
        raise ValueError("'In all five splits' no longer holds for the low-load excess")
    with (RESULTS_DIR / "repeated_noise.csv").open(encoding="utf-8") as stream:
        noisy_fp: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
        for r in csv.DictReader(stream):
            if r["sweeps"] == "benchmark" and r["protocol"] == "frozen":
                cell = noisy_fp.setdefault((r["sigma_db"], r["repeat"]), {})
                cell.setdefault(r["method"], []).append(float(r["false_alarms_pct"]))
    if not all(max(x["transformer"]) < min(x["ssa_residual_uniform"]) for x in noisy_fp.values()):
        raise ValueError("'In all 30 realizations' no longer holds for frozen false alarms")
    arms, noisy_arms = control["benchmark/clean"]["arms"], control["benchmark/noisy_frozen"]["arms"]
    contrast = control["benchmark/clean"]["paired"]["physical_minus_matched"]["f1"]
    noisy_contrast = control["benchmark/noisy_frozen"]["paired"]["physical_minus_matched"]["false_alarms_pct"]
    if _score(arms["physical"]["f1"]["mean"]) != _score(arms["matched"]["f1"]["mean"]):
        raise ValueError("'The same mean F1' no longer holds for the size-matched negatives")
    if not abs(contrast["mean_diff"]) < 0.01:
        raise ValueError("'Paired difference below 0.01' no longer holds")
    with (RESULTS_DIR / "independent_cohort_samples.csv").open(encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    with (RESULTS_DIR / "paired_ratio_load_only.csv").open(encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))

    key = "0.15dB_0.75deg"
    ssa, heur = abl["tf_physics_ssa_fixed_load"], abl["tf_heuristic"]
    f1_ssa, f1_heur = _score(ssa["zero_p975_f1"]["mean"]), _score(heur["zero_p975_f1"]["mean"])
    uni = det["ssa_residual_uniform"]
    f1_uni, ap_uni = _score(uni["zero_p975_f1"]), _score(uni["auc_pr_pi05"])
    noisy, recal = ns["frozen"]["carla_transformer_ssa"][key], ns["recalibrated"]["carla_transformer_ssa"][key]
    ap_uni_noisy = _score(ns["frozen"]["ssa_residual_uniform"][key]["auc_pr_pi05"])
    fp_noisy = _pct(noisy["fp_p975"]["mean"])
    fp_uni = ns["frozen"]["ssa_residual_uniform"][key]["fp_p975"]
    clean = ind["clean_frozen"]["carla_transformer_ssa"]["inband_inrange"]
    tpr, fpr = clean["recall_frozen"]["mean"], clean["fpr_frozen"]["mean"]
    rec_ind, fpr_ind = _pct(100 * tpr), _pct(100 * fpr)
    ppv = 0.05 * tpr / (0.05 * tpr + 0.95 * fpr)
    ind_uni = ind["clean_frozen"]["ssa_residual_uniform"]["inband_inrange"]
    ppv_uni = 0.05 * ind_uni["recall_frozen"] / (0.05 * ind_uni["recall_frozen"] + 0.95 * ind_uni["fpr_frozen"])
    noisy_ind = ind["noisy015_recalibrated"]
    interp = ho["interpolation_excl_3p5_5p5"]["detectors"]["carla_transformer_ssa"]["unseen_clean"]
    extrap = ho["extrapolation_2p5_6p5"]["detectors"]["carla_transformer_ssa"]["unseen_clean"]
    fpr_interp = _pct(100 * interp["fpr_p975"]["mean"])
    err, damp = checks["model_error"], checks["damping_ratio"]
    fit, size = checks["fit_with_and_without_last_two_points"], checks["fault_size_by_load"]
    neg = checks["negative_size"]

    def median_pair(column: str) -> float:
        return 100 * median(float(r[column]) for r in pairs)

    def by_load(stratum: str, low: float, high: float) -> float:
        values = [
            float(r["tf_ssa_detect_rate"]) for r in samples
            if r["stratum"] == stratum and low <= float(r["load_ohm"]) < high
        ]
        return sum(values) / len(values)

    low_tpr, low_fpr = by_load("inband_single", 2, 4), by_load("healthy_inrange", 2, 4)
    low_ppv = 0.05 * low_tpr / (0.05 * low_tpr + 0.95 * low_fpr)
    if fp_uni != 100:
        raise ValueError(f"'Every healthy sweep' no longer holds for uniform fitting: {fp_uni}")
    if not 0.30 < ppv < 0.37:
        raise ValueError(f"'Two in three alarms false' no longer holds: PPV={ppv:.3f}")
    if not 0.15 < low_ppv < 0.25:
        raise ValueError(f"'Four in five alarms false' no longer holds: PPV={low_ppv:.3f}")

    tex, hl, cl = "main.tex", "HIGHLIGHTS.md", "COVER_LETTER.md"
    return [
        (tex, "abstract F1 gain", f"raised mean F1 from {f1_heur} to {f1_ssa}"),
        (tex, "abstract fitting F1", f"better on clean data (F1 of {f1_uni})"),
        (tex, "abstract noisy FP", f"the learned detector {fp_noisy}\\%"),
        (tex, "abstract cohort", f"found {rec_ind}\\% of isolated in-band faults and flagged {fpr_ind}\\% of healthy sweeps"),
        (tex, "abstract load gap", f"raised false alarms to {fpr_interp}\\%"),
        (tex, "damping", f"damping ratio from ${_score(damp['2ohm'])}$ to ${_score(damp['8ohm'])}$, a factor of ${damp['2ohm'] / damp['8ohm']:.1f}$"),
        (tex, "model error", f"800 variable-load sweeps is ${_err(err['full_band_pct'])}\\%$"),
        (tex, "ideal static gain", f"gives ${_pct(err['ideal_static_gain_pct'])}\\%$; and removing all losses gives ${_pct(err['all_losses_removed_pct'])}\\%$"),
        (tex, "high-frequency error", f"median error is ${_pct(err['band_20_50khz_pct'])}\\%$, and it reaches ${_pct(err['last_two_pct'][0])}\\%$ and ${_pct(err['last_two_pct'][1])}\\%$"),
        (tex, "low-frequency switch fault", f"falls from ${_pct(size['Rds_1_2ohm']['dc_100_400hz_pct'])}\\%$ at $2\\,\\Omega$ to ${_err(size['Rds_1_8ohm']['dc_100_400hz_pct'])}\\%$ at $8\\,\\Omega$, whereas over the full sweep it rises from ${_pct(size['Rds_1_2ohm']['full_sweep_pct'])}\\%$ to ${_pct(size['Rds_1_8ohm']['full_sweep_pct'])}\\%$"),
        (tex, "negative size", f"median is ${neg['heuristic']['median']:.1f}$ for the heuristic operations and ${neg['ssa_ratio']['median']:.1f}$ for the SSA ratios, but the 95th percentiles are ${neg['heuristic']['p95']:.0f}$ and ${neg['ssa_ratio']['p95']:.0f}$"),
        (tex, "results F1 gain", f"raises mean $\\Fmain$ from ${f1_heur}$ to ${f1_ssa}$"),
        (tex, "matched negatives", f"(${_score(arms['matched']['f1']['mean'])}$; paired difference below $0.01$, $p = {_score(contrast['p_value_two_sided'])}$)"),
        (tex, "matched worst seed", f"fell to $\\Fmain = {_score(min(arms['matched']['f1']['values']))}$"),
        (tex, "physical worst seed", f"stayed at ${_score(min(arms['physical']['f1']['values']))}$"),
        (tex, "matched noisy false alarms", f"(${_pct(noisy_arms['matched']['false_alarms_pct']['mean'])}$ versus ${_pct(noisy_arms['physical']['false_alarms_pct']['mean'])}$ per 100, $p = {noisy_contrast['p_value_two_sided']:.3f}$)"),
        (tex, "ESR recall gain", f"from ${_pct(100 * heur['recall_esrc_single']['mean'])}\\%$ to ${_pct(100 * ssa['recall_esrc_single']['mean'])}\\%$ for $\\mathrm{{ESR}}_C$ and from ${_pct(100 * heur['recall_esrl_single']['mean'])}\\%$ to ${_pct(100 * ssa['recall_esrl_single']['mean'])}\\%$ for $\\mathrm{{ESR}}_L$"),
        (tex, "pair errors", f"median error of ${_pct(median_pair('nom_ratio_rel_fault_l2'))}\\%$. Knowing the load reduces the error to ${_pct(median_pair('load_only_rel_fault_l2'))}\\%$, and knowing the component values as well reduces it to ${_err(median_pair('known_load_rel_fault_l2'))}\\%$"),
        (tex, "fitting F1 and switch recall", f"reaches $\\Fmain = {f1_uni}$, detects every isolated ESR fault and finds ${_pct(100 * uni['recall_rds1_single'])}\\%$"),
        (tex, "noisy network", f"flags ${fp_noisy}$ per 100 and keeps $\\Fmain = {_score(noisy['zero_p975_f1']['mean'])}$"),
        (tex, "noisy AP", f"falls from ${ap_uni}$ to ${ap_uni_noisy}$, whereas the recalibrated network retains ${_score(recal['auc_pr_pi05']['mean'])}$"),
        (tex, "stronger noise", f"flags ${_pct(ns['frozen']['carla_transformer_ssa']['0.25dB_1.25deg']['fp_p975']['mean'])}$ per 100 at $0.25\\,\\mathrm{{dB}}$ and ${_pct(ns['frozen']['carla_transformer_ssa']['0.40dB_2.00deg']['fp_p975']['mean'])}$ at"),
        (tex, "quiet comparators", f"flag only ${_pct(ns['frozen']['pca_var99'][key]['fp_p975'])}$ and ${_pct(ns['frozen']['ssa_residual_healthy_rms'][key]['fp_p975'])}$ healthy sweeps"),
        (tex, "low-load excess", f"mean difference of ${_pct(load_gap['difference_pct'])}$ points between the two intervals ($95\\%$ interval over sweeps, ${_pct(load_gap['ci_low_pct'])}$--${_pct(load_gap['ci_high_pct'])}$)"),
        (tex, "reserved versus reused", f"they were ${_pct(main_cal['reserved']['false_alarms_pct']['mean'])}\\%$ with reserved sweeps and ${_pct(main_cal['reused']['false_alarms_pct']['mean'])}\\%$ with reused ones on the main test set, and ${_pct(new_cal['reserved']['false_alarms_pct']['mean'])}\\%$ and ${_pct(new_cal['reused']['false_alarms_pct']['mean'])}\\%$"),
        (tex, "threshold spread", f"varied by ${_pct(calibration['threshold']['reserved_cv_pct'])}\\%$ between runs"),
        (tex, "false-alarm range", f"ranged from ${_pct(main_cal['reserved']['false_alarms_pct']['p05'])}$ to ${_pct(main_cal['reserved']['false_alarms_pct']['p95'])}\\%$"),
        (tex, "last two points", f"account for ${_pct(fit['healthy_rms_101']['last_two_share_healthy_pct'])}\\%$ of the squared residual"),
        (tex, "without last two points", f"from {fit['healthy_rms_101']['fp_frozen_015db']} to {fit['healthy_rms_99']['fp_frozen_015db']} per 100"),
        (tex, "cohort rates", f"finds ${rec_ind}\\%$ of the isolated in-band faults and flags ${fpr_ind}\\%$ of healthy sweeps"),
        (tex, "cohort fitting PPV", f"(${_pct(100 * ppv_uni)}\\%$ of alarms correct)"),
        (tex, "cohort noisy F1", f"(${_score(noisy_ind['carla_transformer_ssa']['inband_inrange']['f1_frozen']['mean'])}$ versus ${_score(noisy_ind['ssa_residual_uniform']['inband_inrange']['f1_frozen'])}$; Table"),
        (tex, "low-load false alarms", f"flags about ${round(100 * low_fpr, -1):.0f}\\%$ of healthy sweeps, so around four in five"),
        (tex, "unseen loads", f"flags ${fpr_interp}\\%$ of healthy sweeps in that interval, and when the extremes are withheld, ${_pct(100 * extrap['fpr_p975']['mean'])}\\%$"),
        (tex, "unseen AP", f"($\\AP$ of ${_score(interp['auc_pr_pi05']['mean'])}$ and ${_score(extrap['auc_pr_pi05']['mean'])}$"),
        (tex, "guard band", f"the network detects ${_pct(100 * ind['clean_frozen']['carla_transformer_ssa']['intermediate_guardband']['recall_frozen']['mean'])}\\%$ of cases"),
        (tex, "LOFO worst runs", f"drops to ${_pct(100 * min(lofo['Esr_C']['lofo_zero_p975_recall_single']['values']))}\\%$ ($\\mathrm{{ESR}}_C$) or ${_pct(100 * min(lofo['Esr_L']['lofo_zero_p975_recall_single']['values']))}\\%$ ($\\mathrm{{ESR}}_L$)"),
        (hl, "F1 gain", f"from {f1_heur} to {f1_ssa}"),
        (hl, "noisy FP", f"{fp_noisy}%"),
        (hl, "load gap", f"{fpr_interp}%"),
        (cl, "F1 gain", f"from {f1_heur} to {f1_ssa}"),
        (cl, "fitting F1", f"F1 of {f1_uni}"),
        (cl, "noisy FP", f"{fp_noisy}%"),
        (cl, "cohort", f"{rec_ind}% of isolated in-band faults and flags {fpr_ind}% of healthy sweeps"),
        (cl, "load gap", f"{fpr_interp}%"),
    ]


def check_statements(documents: Dict[str, str], statements: List[Tuple[str, str, str]]) -> List[str]:
    """Require each verified sentence fragment, ignoring line breaks."""
    flat = {name: " ".join(text.split()) for name, text in documents.items()}
    return [
        f"{name}: verified statement '{label}' not found: {fragment}"
        for name, label, fragment in statements
        if " ".join(fragment.split()) not in flat.get(name, "")
    ]


def check_score_precision(documents: Dict[str, str]) -> List[str]:
    """Reject 0.xxx values with three or more decimals outside the allowed contexts.

    Allowed: percent errors below 1% (two significant figures), the p-value, metric
    subscripts and physical quantities with units.
    """
    errors = []
    for name, text in documents.items():
        for match in re.finditer(r"(?<![\d.])0\.\d{3,}(?!\d)", text):
            value = match.group(0)
            before, after = text[max(0, match.start() - 12) : match.start()], text[match.end() : match.end() + 4]
            is_p = value == "0.002" and re.search(r"p\s*=\s*\$?$", before)
            is_small = float(value) < 0.1 and (after.startswith((r"\%", "%")) or name == "tables")
            is_symbol = before.endswith("_{")  # subscript of a metric name
            is_quantity = after.startswith("\\,\\")  # value with a physical unit
            if not (is_p or is_small or is_symbol or is_quantity or before.endswith("$<$")):
                errors.append(f"{name}: over-precise value {value} near '...{before}{value}{after}'")
    return errors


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

    # 6. Every number printed in the paper must be the rounded archived result.
    table_text = "".join(
        (PAPER_DIR / rel).read_text(encoding="utf-8")
        for rel in re.findall(r"\\input\{(tables/[^}]+)\}", tex)
        if (PAPER_DIR / rel).exists()
    )
    errors.extend(check_tables_match_generator(PAPER_DIR))
    documents = {
        name: (PAPER_DIR / name).read_text(encoding="utf-8") if (PAPER_DIR / name).exists() else ""
        for name in ("main.tex", "HIGHLIGHTS.md", "COVER_LETTER.md")
    }
    statements = expected_statements()
    errors.extend(check_statements(documents, statements))
    errors.extend(check_score_precision({**documents, "tables": table_text}))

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
