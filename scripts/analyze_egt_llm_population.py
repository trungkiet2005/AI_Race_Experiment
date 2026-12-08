"""Finite-population EGT with each endpoint's measured behaviour as a fifth strategy.

Rules are in ``docs/egt-llm-population-rules-20261208.md`` (written before the first EGT run, after the behavioural data were seen; Amendment 1 precedes this version).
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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import expit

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
Z_FIN, MU_FIN = 20, 0.05
K_SENS = (2.0, 3.0)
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
    su_cnt = np.array([float(r["player_1_unsafe_count"]) + float(r["player_2_unsafe_count"]) for r in rows])
    su_rounds = np.array([2 * float(r["n_rounds"]) for r in rows])
    self_unsafe = float(su_cnt.sum() / su_rounds.sum())
    self_realised = [float(r["player_1_final_payoff"]) for r in rows] + [
        float(r["player_2_final_payoff"]) for r in rows
    ]
    return {
        "cells": cells,
        "self": selfp,
        "self_unsafe": self_unsafe,
        "su_cnt": su_cnt,
        "su_rounds": su_rounds,
        "n_script": {x: len(cells[x][0]) for x in SCRIPTED},
        "n_self": len(rows),
        "realised": realised,
        "self_realised": self_realised,
    }


def payoff_at(terms: np.ndarray, p: float, idx: np.ndarray | None = None) -> float:
    t = terms if idx is None else terms[idx]
    return float(np.mean(t[..., 0] - p * t[..., 1]))


def build_matrix(data: dict, p: float, rng: np.random.Generator | None):
    """5x5 matrix over SCRIPTED + ['L'] and the L self-play Unsafe rate, both from the same resampled race indices."""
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
    if idx is None:
        u_self = float(data["su_cnt"].sum() / data["su_rounds"].sum())
    else:
        u_self = float(data["su_cnt"][idx].sum() / data["su_rounds"][idx].sum())
    return names, M, u_self


def matched_matrix(slug: str, p: float, cache: dict):
    """Mixture of the measured matrices at the nearest measured stated risks, each re-scored at true risk p."""
    lo = max([r for r in RISKS if r <= p + 1e-12], default=RISKS[0])
    hi = min([r for r in RISKS if r >= p - 1e-12], default=RISKS[-1])
    w = 0.0 if hi == lo else (p - lo) / (hi - lo)
    out = {}
    for r in {lo, hi}:
        if (slug, r) not in cache:
            cache[(slug, r)] = load_endpoint(slug, r)
        out[r] = build_matrix(cache[(slug, r)], p, None)
    names, Mlo, ulo = out[lo]
    _, Mhi, uhi = out[hi]
    M = {k: (1 - w) * Mlo[k] + w * Mhi[k] for k in Mlo}
    return names, M, (1 - w) * ulo + w * uhi


def log_fixation(M, mutant: str, resident: str, beta: float, Z: int = Z) -> float:
    j = np.arange(1, Z)
    fm = ((j - 1) * M[(mutant, mutant)] + (Z - j) * M[(mutant, resident)]) / (Z - 1)
    fr = (j * M[(resident, mutant)] + (Z - j - 1) * M[(resident, resident)]) / (Z - 1)
    cum = np.cumsum(-beta * (fm - fr))
    stacked = np.concatenate(([0.0], cum))
    shift = stacked.max()
    return float(-(shift + np.log(np.exp(stacked - shift).sum())))


def stationary(names, M, beta: float, Z: int = Z) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    n = len(names)
    logrho = {(m, r): log_fixation(M, m, r, beta, Z) for r in names for m in names if m != r}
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


_STRUCT: dict[int, tuple] = {}


def _structure(n: int, Zf: int):
    key = (n, Zf)
    if key in _STRUCT:
        return _STRUCT[key]
    comps = []

    def rec(prefix, left, slots):
        if slots == 1:
            comps.append(prefix + [left])
            return
        for v in range(left + 1):
            rec(prefix + [v], left - v, slots - 1)

    rec([], Zf, n)
    C = np.array(comps)
    index = {tuple(c): i for i, c in enumerate(comps)}
    src, dst, fi, fj = [], [], [], []
    for s_i, c in enumerate(comps):
        for i in range(n):
            if c[i] == 0:
                continue
            for j in range(n):
                if j == i:
                    continue
                d = list(c)
                d[i] -= 1
                d[j] += 1
                src.append(s_i)
                dst.append(index[tuple(d)])
                fi.append(i)
                fj.append(j)
    _STRUCT[key] = (C, np.array(src), np.array(dst), np.array(fi), np.array(fj))
    return _STRUCT[key]


def stationary_finite(names, M, beta: float, Zf: int = Z_FIN, mu: float = MU_FIN):
    """Exact stationary distribution of the full chain (mutation mu, pairwise comparison) over compositions."""
    n = len(names)
    A = np.array([[M[(a, b)] for b in names] for a in names])
    C, src, dst, fi, fj = _structure(n, Zf)
    fit = (C @ A.T - np.diag(A)[None, :]) / (Zf - 1)
    ci = C[src, fi]
    cj = C[src, fj]
    fermi = expit(beta * (fit[src, fj] - fit[src, fi]))
    pr = (ci / Zf) * (mu / (n - 1) + (1 - mu) * (cj / (Zf - 1)) * fermi)
    N = len(C)
    P = sp.csr_matrix((pr, (src, dst)), shape=(N, N))
    out = np.asarray(P.sum(axis=1)).ravel()
    P = P + sp.diags(1.0 - out)
    Aq = (P.T - sp.identity(N)).tolil()
    Aq[N - 1, :] = np.ones(N)
    rhs = np.zeros(N)
    rhs[N - 1] = 1.0
    pi = spla.spsolve(Aq.tocsc(), rhs)
    resid = float(np.abs(P.T @ pi - pi).max())
    pi = np.clip(pi, 0.0, None)
    pi = pi / pi.sum()
    share = (pi[:, None] * C / Zf).sum(axis=0)
    return {names[i]: float(share[i]) for i in range(n)}, resid, float(pi.min())


def unsafe_rate(share: dict[str, float], u: dict[str, float], u_self: float | None) -> float:
    return float(sum(w * (u_self if s == "L" and u_self is not None else u.get(s, 0.0)) for s, w in share.items()))


def dump_matrices() -> None:
    """Point-estimate 5x5 payoff matrices (inputs of every result), one row per ordered pair."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for slug, label in ENDPOINTS.items():
        for r0 in RISKS:
            data = load_endpoint(slug, r0)
            names, M, _ = build_matrix(data, r0, None)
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

    for r in RISKS:
        M4 = scripted_matrix(r)
        for beta in BETAS + tuple(b for b in BETA_SWEEP if b not in BETAS):
            sh, rho = stationary(list(SCRIPTED), M4, beta)
            base_rows.append(
                dict(risk=r, beta=beta, **{f"share_{s}": sh[s] for s in SCRIPTED},
                     unsafe_rate=unsafe_rate(sh, u_script, None),
                     dominant=max(sh, key=sh.get))
            )

    M4 = scripted_matrix(0.6)
    d = max(
        abs(np.exp(log_fixation(M4, m, r, 0.01)) - fixation_probability(M4, m, r, Z=Z, beta=0.01))
        for r in SCRIPTED for m in SCRIPTED if m != r
    )
    check_rows.append(dict(check="vectorised_fixation_vs_repo_beta0.01_max_abs_diff", value=d))

    sens_rows, mc_rows, fin_rows, fin_ref_rows = [], [], [], []
    cache: dict = {}
    for slug, label in ENDPOINTS.items():
        for r0 in RISKS:
            data = load_endpoint(slug, r0)
            cache[(slug, r0)] = data
            exp_mean = np.mean([t for x in SCRIPTED for t in (data["cells"][x][0][:, 0] - r0 * data["cells"][x][0][:, 1])])
            real = np.array(data["realised"])
            se = real.std(ddof=1) / np.sqrt(len(real))
            check_rows.append(dict(check="realised_minus_expected_mean_over_se", endpoint=label, risk=r0,
                                   value=float((real.mean() - exp_mean) / se), n=len(real)))
            names, Mpt, u_pt = build_matrix(data, r0, None)
            boots = [build_matrix(data, r0, rng)[1:] for _ in range(B)]
            u_all = dict(u_script)
            for beta in BETAS:
                sh_pt, rho_pt = stationary(names, Mpt, beta)
                sh4 = [b for b in base_rows if b["risk"] == r0 and b["beta"] == beta][0]
                shares = {s: [] for s in names}
                dv = []
                rhos = {k: [] for k in rho_pt}
                for Mb, ub in boots:
                    shb, rhob = stationary(names, Mb, beta)
                    for s in names:
                        shares[s].append(shb[s])
                    dv.append(unsafe_rate(shb, u_all, ub) - sh4["unsafe_rate"])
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
                d_pt = unsafe_rate(sh_pt, u_all, u_pt) - sh4["unsafe_rate"]
                fr_fav = float(np.mean(np.array(shares["L"]) > 0.2))
                fr_dis = float(np.mean(np.array(shares["L"]) < 0.2))
                tip = ("toward unsafe" if lo(dv) > 0.10 else "toward safe" if hi(dv) < -0.10 else "no tip")
                st_rows.append(dict(endpoint=label, risk=r0, beta=beta,
                                    **{f"share_{s}": sh_pt[s] for s in names},
                                    share_L_lo=lo(shares["L"]), share_L_hi=hi(shares["L"]),
                                    L_status=("favoured" if fr_fav >= 0.95 else "disfavoured" if fr_dis >= 0.95 else "indeterminate"),
                                    unsafe_with_L=unsafe_rate(sh_pt, u_all, u_pt),
                                    unsafe_without_L=sh4["unsafe_rate"],
                                    delta=d_pt, delta_lo=lo(dv), delta_hi=hi(dv), tip=tip,
                                    L_self_unsafe=u_pt))
                if r0 == 0.9:
                    sens_rows.append(dict(endpoint=label, risk=r0, beta=beta, k=1.0,
                                          frac_above=float(np.mean(np.array(dv) > 0.10)),
                                          frac_below=float(np.mean(np.array(dv) < -0.10)), delta_point=d_pt))
                    for k in K_SENS:
                        dk = []
                        for Mb, ub in boots:
                            Mk = dict(Mpt)
                            for key in Mpt:
                                if "L" in key:
                                    Mk[key] = Mpt[key] + k * (Mb[key] - Mpt[key])
                            uk = float(np.clip(u_pt + k * (ub - u_pt), 0.0, 1.0))
                            shk, _ = stationary(names, Mk, beta)
                            dk.append(unsafe_rate(shk, u_all, uk) - sh4["unsafe_rate"])
                        sens_rows.append(dict(endpoint=label, risk=r0, beta=beta, k=k,
                                              frac_above=float(np.mean(np.array(dk) > 0.10)),
                                              frac_below=float(np.mean(np.array(dk) < -0.10)), delta_point=d_pt))
            for beta in BETA_SWEEP:
                sh_pt, _ = stationary(names, Mpt, beta)
                sh4 = [b for b in base_rows if b["risk"] == r0 and b["beta"] == beta][0]
                sweep_rows.append(dict(endpoint=label, risk=r0, beta=beta, share_L=sh_pt["L"],
                                       unsafe_with_L=unsafe_rate(sh_pt, u_all, u_pt),
                                       unsafe_without_L=sh4["unsafe_rate"], dominant=max(sh_pt, key=sh_pt.get)))
            for p in P_GRID:
                namesp, Mp, up = build_matrix(data, p, None)
                for beta in BETAS:
                    sh, _ = stationary(namesp, Mp, beta)
                    sh4p, _ = stationary(list(SCRIPTED), scripted_matrix(p), beta)
                    cf_rows.append(dict(endpoint=label, behaviour_risk=r0, true_risk=p, beta=beta,
                                        share_L=sh["L"], dominant=max(sh, key=sh.get),
                                        unsafe_with_L=unsafe_rate(sh, u_all, up),
                                        unsafe_without_L=unsafe_rate(sh4p, u_script, None),
                                        dominant_without_L=max(sh4p, key=sh4p.get)))
            for beta in BETAS:
                shf, resid, mn = stationary_finite(names, Mpt, beta)
                shs, _ = stationary(names, Mpt, beta, Z=Z_FIN)
                sh4f = [b for b in fin_ref_rows if b["risk"] == r0 and b["beta"] == beta]
                if not sh4f:
                    s4f, r4, m4 = stationary_finite(list(SCRIPTED), scripted_matrix(r0), beta)
                    s4s, _ = stationary(list(SCRIPTED), scripted_matrix(r0), beta, Z=Z_FIN)
                    fin_ref_rows.append(dict(risk=r0, beta=beta, unsafe_finite=unsafe_rate(s4f, u_script, None),
                                             unsafe_smallmut=unsafe_rate(s4s, u_script, None), resid=r4, min_pi=m4))
                    sh4f = fin_ref_rows[-1:]
                fin_rows.append(dict(endpoint=label, risk=r0, beta=beta, Z=Z_FIN, mu=MU_FIN,
                                     **{f"share_{s}": shf[s] for s in names},
                                     unsafe_finite=unsafe_rate(shf, u_all, u_pt),
                                     unsafe_smallmut=unsafe_rate(shs, u_all, u_pt),
                                     share_L_smallmut=shs["L"],
                                     unsafe_ref_finite=sh4f[0]["unsafe_finite"], unsafe_ref_smallmut=sh4f[0]["unsafe_smallmut"],
                                     resid=resid, min_pi=mn))
            print(label, r0, "done", flush=True)

    for slug, label in ENDPOINTS.items():
        for p in P_GRID:
            namesm, Mm, um = matched_matrix(slug, p, cache)
            for beta in BETAS:
                sh, _ = stationary(namesm, Mm, beta)
                sh4p, _ = stationary(list(SCRIPTED), scripted_matrix(p), beta)
                mc_rows.append(dict(endpoint=label, true_risk=p, beta=beta, share_L=sh["L"],
                                    dominant=max(sh, key=sh.get),
                                    unsafe_with_L=unsafe_rate(sh, u_script, um),
                                    unsafe_without_L=unsafe_rate(sh4p, u_script, None),
                                    dominant_without_L=max(sh4p, key=sh4p.get)))
        _, Mchk, _ = matched_matrix(slug, 0.6, cache)
        _, Mref, _ = build_matrix(cache[(slug, 0.6)], 0.6, None)
        check_rows.append(dict(check="matched_equals_measured_at_0.6_max_abs_diff", endpoint=label,
                               value=max(abs(Mchk[k] - Mref[k]) for k in Mref)))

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
    dump("matched_risk_lever.csv", mc_rows)
    dump("sensitivity_noise.csv", sens_rows)
    dump("finite_mutation.csv", fin_rows)
    dump("finite_mutation_reference.csv", fin_ref_rows)
    cf4 = []
    for beta in BETAS:
        for p in P_GRID:
            sh, _ = stationary(list(SCRIPTED), scripted_matrix(p), beta)
            cf4.append(dict(true_risk=p, beta=beta, **{f"share_{s}": sh[s] for s in SCRIPTED},
                            unsafe_rate=unsafe_rate(sh, u_script, None), dominant=max(sh, key=sh.get)))
    dump("four_strategy_risk_grid.csv", cf4)
    manifest = dict(
        rules="docs/egt-llm-population-rules-20261208.md (Amendment 1)", Z=Z, Z_finite=Z_FIN, mu_finite=MU_FIN, k_sens=list(K_SENS), B=B, seed=SEED, betas=list(BETAS),
        inputs={"payoff_v2_sha256": hashlib.sha256(PAYOFF_V2.read_bytes()).hexdigest(),
                "pair_unsafe_sha256": hashlib.sha256(PAIR_UNSAFE.read_bytes()).hexdigest()},
        scripted_unsafe_monomorphic=u_script)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
