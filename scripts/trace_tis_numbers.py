#!/usr/bin/env python3
"""Number trace for paper/journal_tis/main.tex.

Every numeric token in the body is either a generated macro (traced by the builder to results/derived),
or must also occur in the IJCAI manuscript, whose numbers are recomputed by scripts/verify_manuscript_claims.py,
or in the declared design (game constants, thresholds in docs). Anything else is listed for manual tracing.
"""
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
main = (R / "paper/journal_tis/main.tex").read_text()
body = main.split("\\begin{frontmatter}")[1].split("\\bibliographystyle")[0]
body = re.sub(r"%.*", "", body)
body = re.sub(r"\\(label|ref|citep|citet|cite|input|includegraphics)(\[[^\]]*\])?\{[^}]*\}", "", body)
body = re.sub(r"\\[A-Za-z]+\{(sec|fig|tab|app|eq):[^}]*\}", "", body)
ref = (R / "paper/ijcai/main.tex").read_text() + (R / "docs/egt-llm-population-rules-20261208.md").read_text() \
    + (R / "docs/ijcai-round3-e1-rendering-plan-20261208.md").read_text() + (R / "CLAUDE.md").read_text() \
    + (R / "results/derived/best_response/realised_horizon_interaction.json").read_text()
norm = lambda t: t.replace("{,}", "").replace("$", "").replace("\\%", "").replace("\\,", "")
refn = norm(ref)
design = {"1", "2", "3", "4", "5", "6", "7", "9", "10", "20", "100", "0.1", "0.2", "0.6", "0.9", "0.05", "0.95", "1.0", "1.5", "2.0", "0.7", "0.8", "0.75", "0.01", "0.001", "0.5", "2.4", "0.005", "95", "90", "80", "16", "15", "12", "60", "30", "50", "78"}  # 78: share of organisations using AI in 2024, Stanford AI Index 2025 (fetched 2026-12-09)
toks = re.findall(r"(?<![A-Za-z\\])[+-]?\d+(?:\{,\}\d{3})*(?:\.\d+)?", body.replace("$-$", "-"))
bad = []
for t in sorted(set(toks)):
    c = norm(t).lstrip("+").lstrip("-")
    if c in design or c in refn:
        continue
    bad.append(t)
print("tokens:", len(set(toks)), "untraced:", len(bad))
print(bad)
