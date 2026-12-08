"""Download and ingest E5 wave-2 cells whose Kaggle run finished but whose collector was cut off.

Reads docs/e5-assignment.json; for each wave-2 cell not yet in the results tree asks the identity for the route status and,
if Completed, downloads and ingests it under the same plan. Anything else is only reported (no run is started here).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = Path.home() / "PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py"
TASK = "ai-race-scripted-context-mapping"
PLAN = "docs/e5-rendering-opus-gpt55-plan-20261208.md"
wave = int(sys.argv[1]) if len(sys.argv) > 1 else 2
cells = [c for c in json.loads((ROOT / "docs/e5-assignment.json").read_text()) if c["wave"] == wave]
for c in cells:
    name = f"{c['strategy']}_risk{c['risk'].replace('.', 'p')}_{c['context']}_{c['mapping']}"
    if (ROOT / "results/frontier/scripted_context_mapping_campaign" / name / c["model"]).exists():
        print(c["identity"], name, "already ingested")
        continue
    def pool(*a):
        return subprocess.run(["python3", str(POOL), "run", c["identity"], "--", *a], capture_output=True, text=True, cwd=ROOT).stdout
    out = pool("b", "t", "status", TASK, "-m", c["model"])
    st = next((ln.split()[1] for ln in out.splitlines() if ln.split()[:1] == [c["model"]]), "unknown")
    print(c["identity"], name, "route status", st, flush=True)
    if st != "Completed":
        continue
    dl = ROOT / "results/_build/ijcai_revision" / f"E5R_{c['model']}_{name}_{c['identity']}"
    dl.mkdir(parents=True, exist_ok=True)
    pool("b", "t", "download", TASK, "-m", c["model"], "-o", str(dl))
    r = subprocess.run(["python3", "scripts/ingest_scripted_context_cell.py", "--download-root", str(dl), "--identity", c["identity"],
                        "--plan", PLAN, "--expect-route", c["route"]], capture_output=True, text=True, cwd=ROOT)
    print((r.stdout + r.stderr).strip().splitlines()[-1:] or r.returncode, flush=True)
