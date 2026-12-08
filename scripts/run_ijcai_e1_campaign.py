"""Run the 16 slices of docs/ijcai-round3-e1-assignment.json: wave 1 in parallel, wave 2 after.

Threads only wait on subprocesses; nothing heavy runs on this machine. A slice that fails is
left as it is and recorded in the ledger (reserve replacement is a manual, declared step).
"""
import json
import subprocess
import threading
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts" / "run_ijcai_e1_slice.sh"
LEDGER = ROOT / "results" / "_build" / "ijcai_revision" / "e1_ledger.jsonl"
lock = threading.Lock()


def run(cell):
    start = dt.datetime.utcnow().isoformat()
    p = subprocess.run([str(DRIVER), cell["identity"], cell["strategy"], cell["risk"], cell["context"], cell["mapping"]],
                       capture_output=True, text=True)
    row = {"cell": cell, "returncode": p.returncode, "start": start, "end": dt.datetime.utcnow().isoformat(),
           "tail": p.stdout[-400:]}
    with lock:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
    return row


def main():
    cells = json.loads((ROOT / "docs" / "ijcai-round3-e1-assignment.json").read_text())
    for wave in (1, 2):
        sel = [c for c in cells if c["wave"] == wave]
        with ThreadPoolExecutor(max_workers=len(sel)) as ex:
            list(ex.map(run, sel))


if __name__ == "__main__":
    main()
