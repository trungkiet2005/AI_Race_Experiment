#!/usr/bin/env python3
"""Gates for paper/journal_tis: clean archive build twice, refs, anonymity, fonts, number trace."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import anonymity_scan as scan  # noqa: E402

OUT = ROOT / "results/derived/tis_gate"


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="tis_gate_"))
    tar = subprocess.run(["git", "archive", "HEAD", "paper/journal_tis"], cwd=ROOT, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(work)], input=tar.stdout, check=True)
    d = work / "paper/journal_tis"
    (d / "title_page.tex").unlink()
    for name in ("highlights.tex",):
        (d / name).unlink()
    rep = {"head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           "uncommitted_changes_in_journal_dir": bool(run(["git", "status", "--porcelain", "paper/journal_tis"], ROOT).stdout.strip())}
    for step in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                 ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        run(step, d)
    rep["extra_passes"] = 0
    for _ in range(4):
        log = (d / "main.log").read_text(errors="replace")
        if not ("Rerun to get" in log or "may have changed" in log):
            break
        run(["pdflatex", "-interaction=nonstopmode", "main.tex"], d)
        rep["extra_passes"] += 1
    log = (d / "main.log").read_text(errors="replace")
    rep["latex_errors"] = len(re.findall(r"^!", log, re.M))
    rep["undefined_citations"] = len(re.findall(r"Citation `[^']*' .*undefined", log))
    rep["undefined_references"] = len(re.findall(r"Reference `[^']*' .*undefined", log))
    rep["rerun_requested"] = ("Rerun to get" in log or "may have changed" in log)
    pages = run(["pdfinfo", "main.pdf"], d).stdout
    rep["pages"] = int(re.search(r"Pages:\s+(\d+)", pages).group(1))
    fonts = run(["pdffonts", "main.pdf"], d).stdout.splitlines()[2:]
    rep["fonts_total"] = len(fonts)
    rep["fonts_not_embedded"] = [f.split()[0] for f in fonts if len(f.split()) > 4 and f.split()[-5] == "no"]
    pdf = scan.scan_pdf(d / "main.pdf")
    src = scan.scan_tree(d, skip=("__pycache__", "main.pdf", "main.aux", "main.log", "main.out", "main.bbl", "main.blg"))
    rep["anonymity_pdf_hits"] = [str(h) for h in getattr(pdf, "hits", [])][:20]
    rep["anonymity_source_hits"] = [str(h) for h in getattr(src, "hits", [])][:20]
    rep["anonymity_pdf_ok"] = bool(getattr(pdf, "ok", not rep["anonymity_pdf_hits"]))
    rep["anonymity_source_ok"] = bool(getattr(src, "ok", not rep["anonymity_source_hits"]))
    before = (ROOT / "paper/journal_tis/generated/numbers.tex").read_text()
    subprocess.run([sys.executable, "scripts/build_tis_numbers_and_figures.py"], cwd=ROOT, capture_output=True)
    after = (ROOT / "paper/journal_tis/generated/numbers.tex").read_text()
    rep["numbers_regenerate_identically"] = before == after
    used = set(re.findall(r"\\([A-Za-z]+)", (d / "main.tex").read_text()))
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", after))
    rep["macros_defined"] = len(defined)
    rep["macros_used_in_text"] = len(defined & used)
    shutil.copy(d / "main.pdf", OUT / "main_archive_build.pdf")
    ok = (rep["latex_errors"] == 0 and rep["undefined_citations"] == 0 and rep["undefined_references"] == 0
          and not rep["rerun_requested"] and not rep["fonts_not_embedded"] and rep["anonymity_pdf_ok"]
          and rep["anonymity_source_ok"] and rep["numbers_regenerate_identically"])
    rep["pass"] = ok
    (OUT / "gate.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
