"""Unit tests verifying MLWA submission audit helpers and formatting invariants."""

from __future__ import annotations

import shutil

from scripts.audit_mlwa_submission import (
    PAPER_DIR,
    _strip_tex_for_wordcount,
    check_score_precision,
    check_statements,
    check_tables_match_generator,
    expected_statements,
    run_audit,
)


def test_strip_tex_preserves_formatted_prose_words():
    sample = r"""
    \documentclass{elsarticle}
    \begin{document}
    \section{Results}\label{sec:6}
    The \textbf{SSA-ratio Transformer} achieves \emph{robust} detection on \texttt{dataset\_02}.
    \begin{table}\caption{Ignored table}\end{table}
    \end{document}
    """
    words = _strip_tex_for_wordcount(sample).split()
    assert "SSA-ratio" in words
    assert "Transformer" in words
    assert "robust" in words
    assert "Ignored" not in words


def test_highlights_file_respects_elsevier_85_char_limit():
    hl_path = PAPER_DIR / "HIGHLIGHTS.md"
    if not hl_path.exists():
        return
    bullets = [
        line[2:]
        for line in hl_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("- ")
    ]
    assert 3 <= len(bullets) <= 5
    for bullet in bullets:
        assert len(bullet) <= 85, f"Highlight exceeds 85 chars ({len(bullet)}): {bullet}"


def test_mlwa_submission_audit_passes_when_paper_present():
    if not (PAPER_DIR / "main.tex").exists():
        return
    errors = run_audit()
    assert errors == [], f"MLWA submission audit reported errors: {errors}"


def test_paired_ratio_table_uses_homogeneous_inband_recalls():
    from scripts.generate_mlwa_submission_artifacts import (
        _load_csv,
        _pct,
        compute_paired_inband_recalls,
    )

    rows = _load_csv("paired_ratio_audit.csv")
    assert len(rows) > 0
    assert "fault_component" in rows[0]

    # Verify Table 5 on disk matches homogeneous in-band (moderate + severe) recalls
    tab5_path = PAPER_DIR / "tables" / "table05_paired_ratio_audit.tex"
    if not tab5_path.exists():
        return
    tex = tab5_path.read_text(encoding="utf-8")
    assert "LW in-band" in tex
    assert "SSA-res in-band" in tex
    assert "LW all" not in tex
    assert "SSA-res all" not in tex

    mode_order = [
        ("Cout", r"$C_{\mathrm{out}}$"),
        ("Lout", r"$L_{\mathrm{out}}$"),
        ("Esr_C", r"$\mathrm{ESR}_C$"),
        ("Esr_L", r"$\mathrm{ESR}_L$"),
        ("Rds_1", r"$R_{\mathrm{ds},1}$"),
    ]
    load_order = [(2.0, r"$2\,\Omega$"), (4.0, r"$4\,\Omega$"), (8.0, r"$8\,\Omega$")]

    # Extract the 15 data rows between \midrule and \bottomrule
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    data_lines = [
        ln.strip()
        for ln in body.splitlines()
        if ln.strip() and not ln.strip().startswith(r"\addlinespace")
    ]
    assert len(data_lines) == 15

    idx = 0
    for mode_key, _ in mode_order:
        for load_val, load_tex in load_order:
            line = data_lines[idx]
            idx += 1
            assert load_tex in line
            cols = [c.strip().rstrip(r"\\").strip() for c in line.split("&")]
            assert len(cols) == 11
            tf_exp, lw_exp, ssa_exp = compute_paired_inband_recalls(rows, mode_key, load_val)
            assert cols[8] == _pct(tf_exp)
            assert cols[9] == _pct(lw_exp)
            assert cols[10] == _pct(ssa_exp)


def test_audit_rejects_a_changed_number_in_the_text():
    statements = expected_statements()
    documents = {name: "" for name, _, _ in statements}
    for name, _, fragment in statements:
        documents[name] += fragment + "\n"
    assert check_statements(documents, statements) == []
    documents["main.tex"] = documents["main.tex"].replace("from 0.69 to 0.94", "from 0.69 to 0.95")
    errors = check_statements(documents, statements)
    assert len(errors) == 1 and "abstract F1 gain" in errors[0]


def test_audit_rejects_a_changed_table_cell(tmp_path):
    if not (PAPER_DIR / "tables").exists():
        return
    shutil.copytree(PAPER_DIR / "tables", tmp_path / "tables")
    assert check_tables_match_generator(tmp_path) == []
    path = tmp_path / "tables" / "table03_10seed_ablation.tex"
    path.write_text(path.read_text(encoding="utf-8").replace("0.94", "0.95", 1), encoding="utf-8")
    assert check_tables_match_generator(tmp_path) == [
        "Table differs from the archived results: table03_10seed_ablation.tex"
    ]


def test_audit_rejects_over_precise_scores():
    allowed = {"main.tex": r"error of $0.095\%$ and $p = 0.002$ with F1 of 0.94"}
    assert check_score_precision(allowed) == []
    assert len(check_score_precision({"main.tex": "F1 of 0.9417"})) == 1
    assert len(check_score_precision({"main.tex": "AP of 0.901"})) == 1
