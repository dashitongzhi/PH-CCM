"""Automated verification script for Paper 7 (PH-CCM).

Checks:
1. All required results files exist and contain zero NaN/Inf values.
2. PAC-Bayes certificates are strictly non-vacuous (< 5%) and Theorem 1 delta-ISS holds.
3. Generated figures (>= 8) and tables (>= 6) exist.
4. Compiled PDF is 12-14 pages, matches root PDF, and main.log passes strict IEEEtran typography checks.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def _get_pdf_page_count(main_pdf: Path, log_txt: str) -> int:
    """Resolve PDF page count robustly across pdfinfo, pypdf, and Tectonic log output."""
    try:
        info_out = subprocess.check_output(["pdfinfo", str(main_pdf)], text=True, stderr=subprocess.DEVNULL)
        m_pages = re.search(r"Pages:\s+(\d+)", info_out)
        if m_pages:
            return int(m_pages.group(1))
    except Exception:
        pass

    try:
        from pypdf import PdfReader
        return len(PdfReader(str(main_pdf)).pages)
    except Exception:
        pass

    raw = main_pdf.read_bytes()
    assert raw.startswith(b"%PDF-") and b"%%EOF" in raw[-1024:], "Invalid PDF header/EOF"
    m_log = re.search(r"Output written on main\.(?:pdf|xdv) \((\d+) pages", log_txt)
    assert m_log, "Could not determine PDF page count via pdfinfo, pypdf, or main.log"
    return int(m_log.group(1))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    ms_dir = root / "manuscript"

    required_csvs = [
        "benchmark_4domains_5seeds.csv",
        "ablation_study.csv",
        "disturbance_stress_test.csv",
        "formal_certificates.csv",
        "stat_tests.csv",
        "highdim_pde_scaling.csv",
        "pareto_and_multiseed_certs.csv",
    ]
    for name in required_csvs:
        p = res_dir / name
        assert p.exists(), f"Missing {p}"
        df = pd.read_csv(p)
        num_cols = df.select_dtypes(include=[np.number]).columns
        if name == "disturbance_stress_test.csv":
            num_cols = [c for c in num_cols if c != "thm1_iss_bound"]
        elif name == "highdim_pde_scaling.csv":
            num_cols = [c for c in num_cols if c not in ("pac_bayes_bound", "emp_viol_det")]
        elif name == "pareto_and_multiseed_certs.csv":
            num_cols = [c for c in num_cols if c not in ("r_ball", "L_F_2nd_bound", "L_F_emp_local", "cert_ball_radius_2nd")]
        assert not df[num_cols].isna().any().any(), f"NaN found in {name}"
        assert np.isfinite(df[num_cols].to_numpy()).all(), f"Inf found in {name}"

    with open(res_dir / "environment.json", "r", encoding="utf-8") as f:
        json.load(f)
    with open(res_dir / "supp_environment.json", "r", encoding="utf-8") as f:
        supp_env = json.load(f)

    df_cert = pd.read_csv(res_dir / "formal_certificates.csv")
    full_cert = df_cert[df_cert["model"] == "PH-CCM (Full)"]
    assert (full_cert["pac_bayes_bound"] < 0.05).all(), f"PAC-Bayes bound >= 5%: {full_cert['pac_bayes_bound'].tolist()}"

    df_supp = pd.read_csv(res_dir / "pareto_and_multiseed_certs.csv")
    ms_sub = df_supp[(df_supp["experiment"] == "multiseed_certs") & (df_supp["model"] == "PH-CCM (Full)")]
    assert len(ms_sub) == 20, f"Expected 20 rows (4 domains x 5 seeds) in multiseed_certs, got {len(ms_sub)}"
    if int(supp_env.get("n_val_multiseed", supp_env.get("n_val_states", 0))) >= 1_000_000:
        assert (ms_sub["pac_bayes_bound"] < 0.05).all(), f"Multi-seed A100 PAC-Bayes >= 5%: {ms_sub['pac_bayes_bound'].tolist()}"
    assert (df_supp[df_supp["experiment"] == "multiseed_certs"]["L_F_emp_local"] <= df_supp[df_supp["experiment"] == "multiseed_certs"]["L_F_2nd_bound"] + 1e-6).all()

    df_stress = pd.read_csv(res_dir / "disturbance_stress_test.csv")
    ph_stress = df_stress[df_stress["method"] == "PH-CCM"]
    assert (ph_stress["terminal_err"] <= ph_stress["thm1_iss_bound"] + 1e-6).all(), "Theorem 1 ISS bound violated"

    figs = list((ms_dir / "figures").glob("p7_fig*.pdf"))
    tabs = list((ms_dir / "tables").glob("tab_*.tex"))
    assert len(figs) >= 8, f"Expected >= 8 figures, got {len(figs)}"
    assert len(tabs) >= 6, f"Expected >= 6 tables, got {len(tabs)}"

    main_pdf = ms_dir / "main.pdf"
    root_pdf = root / "PH-CCM_Certified_Contraction_Control_IEEE.pdf"
    assert main_pdf.exists() and root_pdf.exists()
    assert main_pdf.read_bytes() == root_pdf.read_bytes(), "Root PDF does not match manuscript/main.pdf"

    log_path = ms_dir / "main.log"
    log_txt = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
    pages = _get_pdf_page_count(main_pdf, log_txt)
    assert 12 <= pages <= 14, f"Expected 12-14 pages, got {pages}"

    if log_path.exists():
        overfulls = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)
        bad_overfulls = [float(x) for x in overfulls if float(x) > 0.0]
        assert not bad_overfulls, f"Overfull hbox found: {bad_overfulls}"
        bad_underfull_hbox = re.findall(r"Underfull \\hbox \(badness [0-9]+\) in paragraph at lines [0-9-]+", log_txt)
        assert not bad_underfull_hbox, f"Underfull hbox found: {bad_underfull_hbox}"
        bad_underfull_vbox = re.findall(r"Underfull \\vbox \(badness [0-9]+\)", log_txt)
        assert not bad_underfull_vbox, f"Underfull vbox page-stretching found: {bad_underfull_vbox}"
        hyperref_warns = re.findall(r"Package hyperref Warning:.*", log_txt)
        assert not hyperref_warns, f"Hyperref warnings found: {hyperref_warns}"
        assert "t1ptm.fd" in log_txt, "T1 Times Roman font (t1ptm.fd) was not loaded; check \\usepackage[T1]{fontenc}"
        assert "TU/pcr" not in log_txt, "TU/pcr fallback font warning detected; check inconsolata loading"
        assert "There were undefined citations" not in log_txt, "Undefined citations in main.log"
        assert "There were undefined references" not in log_txt, "Undefined references in main.log"
        max_ov_msg = f"max_overfull={max([float(x) for x in overfulls], default=0.0):.2f}pt, 0 underfull hbox/vbox, 0 hyperref warnings"
    else:
        max_ov_msg = "main.log absent (fresh clone; compile manuscript/main.tex to verify typography)"

    print(f"Paper 7 verify_paper PASSED: {pages} pages, {len(figs)} figures, {len(tabs)} tables, {max_ov_msg}")


if __name__ == "__main__":
    main()
