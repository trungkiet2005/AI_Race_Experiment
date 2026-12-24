"""Exact beta=2 long-run Unsafe rate between the 0.05 grid points. Run: python3 -I formal/check_lever_beta2.py"""
import contextlib, io, runpy
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).parent / "check_egt.py"))
for p in (0.6, 0.62, 0.63, 0.635, 0.64, 0.65):
    print(p, f"{float(g['four_unsafe'](p, '2')):.4f}")
