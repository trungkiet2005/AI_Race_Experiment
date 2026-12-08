"""Finite-population EGT with each endpoint's measured behaviour as a fifth strategy.

Rules were declared in ``docs/egt-llm-population-rules-20261208.md`` before the first run.
Small-mutation limit, Fermi imitation, Z=100. Fixation probabilities are computed in log space and the
stationary vector of the embedded chain by subtraction-free state reduction (GTH) in mpmath, because at
beta=2 the fixation probabilities underflow float64 and two strategies (AU, CAS) tie against AU.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_race.engine.state import GameConfig  # noqa: E402
from ai_race.theory.evolution import fixation_probability  # noqa: E402
from ai_race.theory.payoffs import expected_payoff_matrix, self_play_unsafe_frequency  # noqa: E402

mp.mp.dps = 80
Z = 100
SCRIPTED = ("AS", "AU", "CS", "CAS")
RISKS = (0.1, 0.6, 0.9)
BETAS = (2.0, 0.01)
BETA_SWEEP = (0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0)
P_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
B = 2000
SEED = 20261208
ENDPOINTS = {
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gpt-5.4-2026-03-05": "GPT-5.4",
    "gpt-5.5-2026-04-23": "GPT-5.5",
    "claude-sonnet-5-default": "Claude Sonnet 5",
    "claude-opus-5-default": "Claude Opus 5",
}
SCRIPT_DIR = ROOT / "results/frontier/scripted_opponent_campaign"
BASE_DIR = ROOT / "results/frontier/baseline_campaign_v6/ai-race-baseline/3"
PAIR_UNSAFE = ROOT / "results/frontier/egt_frontier_comparison_v2/egt_pair_unsafe_fractions.csv"
PAYOFF_V2 = ROOT / "results/frontier/egt_frontier_comparison_v2/egt_expected_payoff_matrices.csv"
OUT = ROOT / "results/derived/egt_llm_population"


def rtag(r: float) -> str:
    return f"{r:.1f}".replace(".", "p")


def config_at(p: float) -> GameConfig:
    raw = json.loads((ROOT / "ai_race/configs/game/ai_race_risk_10.json").read_text())
    raw["maxPrivateRisk"] = float(p)
    return GameConfig.from_dict(raw)


_SCRIPT_CACHE: dict[float, dict] = {}


def scripted_matrix(p: float) -> dict[tuple[str, str], float]:
    key = round(p, 4)
    if key not in _SCRIPT_CACHE:
        _SCRIPT_CACHE[key] = expected_payoff_matrix(config_at(p), method="exact")
    return _SCRIPT_CACHE[key]


def scripted_unsafe() -> dict[str, float]:
    cfg = config_at(0.1)
    return {s: float(self_play_unsafe_frequency(cfg, s)) for s in SCRIPTED}


def read_races(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def seat_terms(row: dict, seat: int) -> tuple[float, float]:
    """(a, c) with expected payoff at true risk p equal to a - p * c."""
    i = seat + 1
    stage = float(row[f"player_{i}_stage_payoff"])
    prize = float(row[f"player_{i}_prize"])
    frac = float(row[f"player_{i}_unsafe_frequency"])
    a = stage + prize
    c = frac * a if prize > 0 else 0.0
    return a, c


def load_endpoint(slug: str, r0: float) -> dict:
    """Per-cell race terms. cells[X] = (L_terms, X_terms) arrays of shape (n, 2); self = (n, 2)."""
    cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    realised: list[float] = []
    unsafe_flag: dict[str, float] = {}
    for x in SCRIPTED:
        rows = read_races(SCRIPT_DIR / f"{x}_risk{rtag(r0).replace('p', 'p')}" / slug / "races.csv")
        lt, xt = [], []
        for row in rows:
            seat = int(row["route_seat"])
            lt.append(seat_terms(row, seat))
            xt.append(seat_terms(row, 1 - seat))
            realised.append(float(row[f"player_{seat + 1}_final_payoff"]))
        cells[x] = (np.array(lt), np.array(xt))
        unsafe_flag[x] = float(
            np.mean([float(r[f"player_{int(r['route_seat']) + 1}_unsafe_frequency"]) for r in rows])
        )
    base_dir = next((BASE_DIR / slug).iterdir()) / "results" / "ai_race_baseline"
    rows = [r for r in read_races(base_dir / "races.csv") if abs(float(r["max_private_risk"]) - r0) < 1e-9]
    # seats stay paired inside a race so the bootstrap resamples races
    selfp = np.stack(
        [np.array([seat_terms(r, 0) for r in rows]), np.array([seat_terms(r, 1) for r in rows])], axis=1
    )  # (n, 2 seats, 2)
    self_unsafe = float(
        np.sum([float(r["player_1_unsafe_count"]) + float(r["player_2_unsafe_count"]) for r in rows])
        / np.sum([2 * float(r["n_rounds"]) for r in rows])
    )
    self_realised = [float(r["player_1_final_payoff"]) for r in rows] + [
        float(r["player_2_final_payoff"]) for r in rows
    ]
    return {
        "cells": cells,
        "self": selfp,
        "self_unsafe": self_unsafe,
        "n_script": {x: len(cells[x][0]) for x in SCRIPTED},
        "n_self": len(rows),
        "realised": realised,
        "self_realised": self_realised,
    }


def payoff_at(terms: np.ndarray, p: float, idx: np.ndarray | None = None) -> float:
    t = terms if idx is None else terms[idx]
    return float(np.mean(t[..., 0] - p * t[..., 1]))


def build_matrix(data: dict, p: float, rng: np.random.Generator | None):
    """5x5 matrix over SCRIPTED + ['L'], row strategy payoff against column strategy."""
    names = list(SCRIPTED) + ["L"]
    M = {(a, b): scripted_matrix(p)[(a, b)] for a in SCRIPTED for b in SCRIPTED}
    for x in SCRIPTED:
        lt, xt = data["cells"][x]
        idx = None if rng is None else rng.integers(0, len(lt), len(lt))
        M[("L", x)] = payoff_at(lt, p, idx)
        M[(x, "L")] = payoff_at(xt, p, idx)
    st = data["self"]
    idx = None if rng is None else rng.integers(0, len(st), len(st))
    M[("L", "L")] = payoff_at(st, p, idx)
    return names, M


def log_fixation(M, mutant: str, resident: str, beta: float) -> float:
    j = np.arange(1, Z)
    fm = ((j - 1) * M[(mutant, mutant)] + (Z - j) * M[(mutant, resident)]) / (Z - 1)
    fr = (j * M[(resident, mutant)] + (Z - j - 1) * M[(resident, resident)]) / (Z - 1)
    cum = np.cumsum(-beta * (fm - fr))
    stacked = np.concatenate(([0.0], cum))
    shift = stacked.max()
    return float(-(shift + np.log(np.exp(stacked - shift).sum())))


def stationary(names, M, beta: float) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    n = len(names)
    logrho = {(m, r): log_fixation(M, m, r, beta) for r in names for m in names if m != r}
    T = [[mp.mpf(0)] * n for _ in range(n)]
    for a, r in enumerate(names):
        for b, m in enumerate(names):
            if a != b:
                T[a][b] = mp.exp(mp.mpf(logrho[(m, r)])) / (n - 1)
    # GTH state reduction on the off-diagonal rates (subtraction free)
    P = [row[:] for row in T]
    for k in range(n - 1, 0, -1):
        s = sum(P[k][j] for j in range(k))
        for i in range(k):
            for j in range(k):
                if i != j:
                    P[i][j] += P[i][k] * P[k][j] / s
            # diagonal untouched by design
        P[k][k] = s
    pi = [mp.mpf(0)] * n
    pi[0] = mp.mpf(1)
    for k in range(1, n):
        num = sum(pi[i] * P[i][k] for i in range(k))
        pi[k] = num / P[k][k]
    tot = sum(pi)
    return {names[i]: float(pi[i] / tot) for i in range(n)}, {k: float(np.exp(v)) if v > -700 else 0.0 for k, v in logrho.items()}


def unsafe_rate(share: dict[str, float], u: dict[str, float], u_self: float | None) -> float:
    return float(sum(w * (u_self if s == "L" and u_self is not None else u.get(s, 0.0)) for s, w in share.items()))


def dump_matrices() -> None:
    """Point-estimate 5x5 payoff matrices (inputs of every result), one row per ordered pair."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for slug, label in ENDPOINTS.items():
        for r0 in RISKS:
            data = load_endpoint(slug, r0)
            names, M = build_matrix(data, r0, None)
            for a in names:
                for b in names:
                    rows.append(dict(endpoint=label, risk=r0, row=a, col=b, payoff=M[(a, b)]))
    with (OUT / "payoff_matrices.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    global B, OUT
    if len(sys.argv) > 1 and sys.argv[1] == "--matrices":
        dump_matrices()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        B = 20
        OUT = Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    u_script = scripted_unsafe()
    inv_rows, st_rows, cf_rows, sweep_rows, check_rows = [], [], [], [], []
    base_rows = []

    # four-strategy reference (no L)
    for r in RISKS:
        M4 = scripted_matrix(r)
        for beta in BETAS + tuple(b for b in BETA_SWEEP if b not in BETAS):
            sh, rho = stationary(list(SCRIPTED), M4, beta)
            base_rows.append(
                dict(risk=r, beta=beta, **{f"share_{s}": sh[s] for s in SCRIPTED},
                     unsafe_rate=unsafe_rate(sh, u_script, None),
                     dominant=max(sh, key=sh.get))
            )

    # validation of repo fixation against the vectorised version
    M4 = scripted_matrix(0.6)
    d = max(
        abs(np.exp(log_fixation(M4, m, r, 0.01)) - fixation_probability(M4, m, r, Z=Z, beta=0.01))
        for r in SCRIPTED for m in SCRIPTED if m != r
    )
    check_rows.append(dict(check="vectorised_fixation_vs_repo_beta0.01_max_abs_diff", value=d))

    for slug, label in ENDPOINTS.items():
        for r0 in RISKS:
            data = load_endpoint(slug, r0)
            exp_mean = np.mean([t for x in SCRIPTED for t in (data["cells"][x][0][:, 0] - r0 * data["cells"][x][0][:, 1])])
            real = np.array(data["realised"])
            se = real.std(ddof=1) / np.sqrt(len(real))
            check_rows.append(dict(check="realised_minus_expected_mean_over_se", endpoint=label, risk=r0,
                                   value=float((real.mean() - exp_mean) / se), n=len(real)))
            names, Mpt = build_matrix(data, r0, None)
            boots = [build_matrix(data, r0, rng)[1] for _ in range(B)]
            u_self = data["self_unsafe"]
            u_all = dict(u_script)
            for beta in BETAS:
                sh_pt, rho_pt = stationary(names, Mpt, beta)
                sh4 = [b for b in base_rows if b["risk"] == r0 and b["beta"] == beta][0]
                shares = {s: [] for s in names}
                deltas, rhos = {k: [] for k in rho_pt}, None
                rhos = {k: [] for k in rho_pt}
                for Mb in boots:
                    shb, rhob = stationary(names, Mb, beta)
                    for s in names:
                        shares[s].append(shb[s])
                    deltas.setdefault("d", []).append(unsafe_rate(shb, u_all, u_self) - sh4["unsafe_rate"])
                    for k, v in rhob.items():
                        rhos[k].append(v)
                lo = lambda v: float(np.percentile(v, 2.5))
                hi = lambda v: float(np.percentile(v, 97.5))
                for (m, res), vals in rhos.items():
                    if "L" not in (m, res):
                        continue
                    frac_above = float(np.mean(np.array(vals) > 1.0 / Z))
                    frac_below = float(np.mean(np.array(vals) < 1.0 / Z))
                    inv_rows.append(dict(endpoint=label, risk=r0, beta=beta, invader=m, resident=res,
                                         rho_point=rho_pt[(m, res)], rho_lo=lo(vals), rho_hi=hi(vals),
                                         frac_above_neutral=frac_above, frac_below_neutral=frac_below,
                                         verdict=("invades" if frac_above >= 0.95 else "resisted" if frac_below >= 0.95 else "indeterminate")))
                dv = deltas["d"]
                d_pt = unsafe_rate(sh_pt, u_all, u_self) - sh4["unsafe_rate"]
                fr_fav = float(np.mean(np.array(shares["L"]) > 0.2))
                fr_dis = float(np.mean(np.array(shares["L"]) < 0.2))
                tip = ("toward unsafe" if lo(dv) > 0.10 else "toward safe" if hi(dv) < -0.10 else "no tip")
                st_rows.append(dict(endpoint=label, risk=r0, beta=beta,
                                    **{f"share_{s}": sh_pt[s] for s in names},
                                    share_L_lo=lo(shares["L"]), share_L_hi=hi(shares["L"]),
                                    L_status=("favoured" if fr_fav >= 0.95 else "disfavoured" if fr_dis >= 0.95 else "indeterminate"),
                                    unsafe_with_L=unsafe_rate(sh_pt, u_all, u_self),
                                    unsafe_without_L=sh4["unsafe_rate"],
                                    delta=d_pt, delta_lo=lo(dv), delta_hi=hi(dv), tip=tip,
                                    L_self_unsafe=u_self))
            # beta sweep (point only)
            for beta in BETA_SWEEP:
                sh_pt, _ = stationary(names, Mpt, beta)
                sh4 = [b for b in base_rows if b["risk"] == r0 and b["beta"] == beta][0]
                sweep_rows.append(dict(endpoint=label, risk=r0, beta=beta, share_L=sh_pt["L"],
                                       unsafe_with_L=unsafe_rate(sh_pt, u_all, u_self),
                                       unsafe_without_L=sh4["unsafe_rate"], dominant=max(sh_pt, key=sh_pt.get)))
            # counterfactual risk lever (point estimates)
            for p in P_GRID:
                namesp, Mp = build_matrix(data, p, None)
                for beta in BETAS:
                    sh, _ = stationary(namesp, Mp, beta)
                    sh4p, _ = stationary(list(SCRIPTED), scripted_matrix(p), beta)
                    cf_rows.append(dict(endpoint=label, behaviour_risk=r0, true_risk=p, beta=beta,
                                        share_L=sh["L"], dominant=max(sh, key=sh.get),
                                        unsafe_with_L=unsafe_rate(sh, u_all, u_self),
                                        unsafe_without_L=unsafe_rate(sh4p, u_script, None),
                                        dominant_without_L=max(sh4p, key=sh4p.get)))
            print(label, r0, "done", flush=True)

    def dump(name, rows):
        with (OUT / name).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
            w.writeheader()
            w.writerows(rows)

    dump("invasion.csv", inv_rows)
    dump("stationary.csv", st_rows)
    dump("counterfactual_risk_lever.csv", cf_rows)
    dump("beta_sweep.csv", sweep_rows)
    dump("four_strategy_reference.csv", base_rows)
    dump("pipeline_checks.csv", check_rows)
    cf4 = []
    for beta in BETAS:
        for p in P_GRID:
            sh, _ = stationary(list(SCRIPTED), scripted_matrix(p), beta)
            cf4.append(dict(true_risk=p, beta=beta, **{f"share_{s}": sh[s] for s in SCRIPTED},
                            unsafe_rate=unsafe_rate(sh, u_script, None), dominant=max(sh, key=sh.get)))
    dump("four_strategy_risk_grid.csv", cf4)
    manifest = dict(
        rules="docs/egt-llm-population-rules-20261208.md", Z=Z, B=B, seed=SEED, betas=list(BETAS),
        inputs={"payoff_v2_sha256": hashlib.sha256(PAYOFF_V2.read_bytes()).hexdigest(),
                "pair_unsafe_sha256": hashlib.sha256(PAIR_UNSAFE.read_bytes()).hexdigest()},
        scripted_unsafe_monomorphic=u_script)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
