#!/usr/bin/env python3
"""Round-3 item E5: can other decision models produce the rival-by-risk interaction signs?

Rules R5 and R6 are frozen in docs/ijcai-round3-e4-e5-decision-rules.md and were committed
before this script was first run. Stored decisions only; no endpoint is queried.

Models, each solved by dynamic programming against the four scripted rivals:
  bayes   Bayesian learner: uniform prior over the four rival types, updated on the history
  crra    risk-averse best response on the terminal payoff (rho 0.5, 1, 2), exact and logit
  eps     exact best response mixed with a coin flip (epsilon fitted by maximum likelihood)
  level1  best response (exact and logit) to a rival believed to move at random
Interaction = race-weighted [(AU-AS)_0.9 - (AU-AS)_0.1] from the exact forward distribution.

Outputs under results/derived/e5_alternative_benchmarks/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_best_response as br  # noqa: E402
from scripts import analyze_quantal_fit as qf  # noqa: E402

OUT = ROOT / "results" / "derived" / "e5_alternative_benchmarks"
CAP = 60
N = CAP + 3
MIN_ROUNDS, STOP = 5, 0.2
LAMS = np.concatenate([[0.0], np.logspace(-3, 1.5, 46)])
LAMS_CRRA = np.logspace(-1.5, 2.5, 37)
EPS_GRID = np.linspace(0.0, 1.0, 51)
RHOS = (0.5, 1.0, 2.0)
SCRIPT_RIVALS = ("AS", "AU")
RISKS = (0.1, 0.9)
ORIG_TV = br.terminal_value


def crra_terminal(rho):
    def util(y):
        y = np.maximum(y, 0.0)
        return np.log1p(y) if rho == 1.0 else ((y + 1.0) ** (1.0 - rho) - 1.0) / (1.0 - rho)

    def tv(r, u, v, risk_max, prize):
        stage = r + 1.4 * u - 0.4 * v
        risk = np.clip(risk_max * u / r, 0.0, 1.0)
        win = (r + 0.5 * u) > (r + 0.5 * v) + 1e-9
        tie = np.abs(u - v) * 0.5 <= 1e-9
        part = np.where(win, prize, np.where(tie, prize / 2.0, 0.0))
        elig = win | tie
        return np.where(elig, (1.0 - risk) * util(stage + part), util(stage + part))
    return tv


def shift(m, du, dv):
    return br._shift(m, du, dv)


def shift_back(m, du, dv):
    return br._shift_back(m, du, dv)


def sol_from_logits(Z, strategy):
    pol = {r: 1.0 / (1.0 + np.exp(-np.clip(Z[r], -700, 700))) for r in range(CAP)}
    return {"policy": pol, "strategy": strategy, "cap": CAP, "n": N,
            "min_rounds": MIN_ROUNDS, "stop_prob": STOP}


def race_rate(sol):
    return br.forward(sol)["race_mean_unsafe_rate"]


def interaction_from_rates(rate):
    return (rate[("AU", 0.9)] - rate[("AS", 0.9)]) - (rate[("AU", 0.1)] - rate[("AS", 0.1)])


def pred_exact_family(lam, rival="scripted", belief=0.5, rho=None):
    """Interaction under br (lam None) or logit QRE, scripted or fixed-belief, optional CRRA."""
    br.terminal_value = ORIG_TV if rho is None else crra_terminal(rho)
    try:
        rate = {}
        for s in SCRIPT_RIVALS:
            for k in RISKS:
                if lam is None:
                    if rival == "scripted":
                        sol = br.solve(s, k, lam=None, tie="mix", cap=CAP)
                    else:
                        Zq = exact_belief_policy(k, belief)
                        sol = sol_from_logits(Zq, s)
                else:
                    rp = qf.scripted(s) if rival == "scripted" else qf.fixed_belief(belief)
                    sol = sol_from_logits(qf.solve_qre(rp, k, lam, cap=CAP), s)
                rate[(s, k)] = race_rate(sol)
        return interaction_from_rates(rate)
    finally:
        br.terminal_value = ORIG_TV


def exact_belief_policy(k, belief):
    return qf.solve_qre(qf.fixed_belief(belief), k, 1e6, cap=CAP)


def types_pred(t, r, last):
    if t == 0:
        return 0
    if t == 1:
        return 1
    if r == 0:
        return 0 if t == 2 else 1
    return last


def consist_mask(r, last, b):
    m = 0
    for t in range(4):
        if types_pred(t, r, last) == b:
            m |= 1 << t
    return m


def solve_bayes(risk, lam):
    """Backward induction for the Bayesian learner; lam None is exact. Returns Z[r, mask, last, u, v]."""
    uu, vv = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float), indexing="ij")
    Wn = None
    Z = np.zeros((CAP, 16, 2, N, N))
    for r in range(CAP, -1, -1):
        if r == CAP:
            t = br.terminal_value(r, uu, vv, risk, 100.0)
            Wn = np.broadcast_to(t, (16, 2, N, N)).copy()
            continue
        term = br.terminal_value(r, uu, vv, risk, 100.0) if r >= 1 else None
        Wr = np.zeros((16, 2, N, N))
        for mask in range(1, 16):
            types = [t for t in range(4) if mask >> t & 1]
            for last in (0, 1):
                pb1 = np.mean([types_pred(t, r, last) for t in types])
                wts = {1: pb1, 0: 1.0 - pb1}
                q = []
                for a in (0, 1):
                    val = np.zeros((N, N))
                    for b in (0, 1):
                        if wts[b] <= 0:
                            continue
                        nm = mask & consist_mask(r, last, b)
                        val = val + wts[b] * shift(Wn[nm, a], a, b)
                    q.append(val)
                d = q[1] - q[0]
                if lam is None:
                    p = np.where(d > 1e-9, 1.0, np.where(d < -1e-9, 0.0, 0.5))
                    Z[r, mask, last] = np.where(d > 1e-9, 700.0, np.where(d < -1e-9, -700.0, 0.0))
                else:
                    z = np.clip(lam * d, -700, 700)
                    p = 1.0 / (1.0 + np.exp(-z))
                    Z[r, mask, last] = z
                cont = (1.0 - p) * q[0] + p * q[1]
                if r == 0:
                    Wr[mask, last] = cont
                elif r >= MIN_ROUNDS:
                    Wr[mask, last] = STOP * term + (1.0 - STOP) * cont
                else:
                    Wr[mask, last] = cont
        Wn = Wr
    return Z


def forward_bayes(Z, strategy):
    mass = np.zeros((16, 2, N, N))
    mass[15, 0, 0, 0] = 1.0
    rate = 0.0
    uidx = np.arange(N, dtype=float)[:, None]
    for r in range(CAP):
        new = np.zeros_like(mass)
        for mask in range(1, 16):
            for last in (0, 1):
                m = mass[mask, last]
                if not m.any():
                    continue
                p = 1.0 / (1.0 + np.exp(-np.clip(Z[r, mask, last], -700, 700)))
                b = br.rival_move(strategy, r, last)
                nm = mask & consist_mask(r, last, b)
                for a in (0, 1):
                    pa = p if a else 1.0 - p
                    new[nm, a] += shift_back(m * pa, a, b)
        r1 = r + 1
        if r1 >= MIN_ROUNDS:
            sm = new * (1.0 if r1 >= CAP else STOP)
            rate += float((sm.sum(axis=(0, 1)) * (uidx / r1)).sum())
            new = new - sm
        mass = new
    return rate


def pred_bayes(lam):
    rate = {}
    for k in RISKS:
        Z = solve_bayes(k, lam)
        for s in SCRIPT_RIVALS:
            rate[(s, k)] = forward_bayes(Z, s)
    return interaction_from_rates(rate)


def bayes_masks(D):
    """Consistent-type mask before each decision, from the recorded history."""
    masks = np.zeros(len(D), dtype=int)
    D = D.reset_index(drop=True)
    for gid, g in D.groupby(["endpoint", "block", "game_id"], sort=False):
        g = g.sort_values("round")
        idx = g.index.to_numpy()
        v = g["v"].to_numpy()
        last = g["last"].to_numpy()
        mask = 15
        for j, ix in enumerate(idx):
            masks[ix] = mask
            if j + 1 < len(idx):
                b = int(v[j + 1] - v[j])
                mask &= consist_mask(j, int(last[j]), b)
    return masks


def interaction_dec_ll(Z4, D, cols):
    r, u, v, last, y = (D[c].to_numpy() for c in cols)
    return qf.log_lik(Z4[r, last, u, v], y)


def fit_models(D, scopes):
    r_ = D["r"].to_numpy()
    assert r_.max() < CAP - 2, "decision rounds exceed the dynamic-programming cap"
    D = D.reset_index(drop=True)
    D["mask"] = bayes_masks(D)
    mk = D["mask"].to_numpy()
    u_, v_, l_, y_ = (D[c].to_numpy() for c in ("u", "v", "last", "y"))
    st, rk, ep, bl = (D[c].to_numpy() for c in ("strategy", "risk", "endpoint", "block"))
    res = {}

    def scope_mask(e, blocks):
        return (ep == e) & np.isin(bl, blocks)

    curves = {}
    for tag in ("bayes", "level1", "crra0.5", "crra1.0", "crra2.0"):
        curves[tag] = {}
    for e, lab, blocks in scopes:
        sm = scope_mask(e, blocks)
        n_scope = int(sm.sum())
        curves["bayes"][(e, lab)] = np.zeros(len(LAMS))
        curves["level1"][(e, lab)] = np.zeros(len(LAMS))
        res[(e, lab)] = {"n": n_scope}
    for k in qf.RISKS:
        for j, lam in enumerate(LAMS):
            Zb = solve_bayes(k, lam)
            Zl = qf.solve_qre(qf.fixed_belief(0.5), k, lam, cap=CAP)
            mrisk = rk == k
            for e, lab, blocks in scopes:
                m = scope_mask(e, blocks) & mrisk
                if not m.any():
                    continue
                curves["bayes"][(e, lab)][j] += qf.log_lik(Zb[r_[m], mk[m], l_[m], u_[m], v_[m]], y_[m]).sum()
                curves["level1"][(e, lab)][j] += qf.log_lik(Zl[r_[m], l_[m], u_[m], v_[m]], y_[m]).sum()
        print("fit bayes/level1 risk", k, flush=True)
    for rho in RHOS:
        tag = f"crra{rho}"
        br.terminal_value = crra_terminal(rho)
        try:
            for e, lab, blocks in scopes:
                curves[tag][(e, lab)] = np.zeros(len(LAMS_CRRA))
            for s in qf.STRATS:
                for k in qf.RISKS:
                    for j, lam in enumerate(LAMS_CRRA):
                        Z = qf.solve_qre(qf.scripted(s), k, lam, cap=CAP)
                        mcell = (st == s) & (rk == k)
                        for e, lab, blocks in scopes:
                            m = scope_mask(e, blocks) & mcell
                            if m.any():
                                curves[tag][(e, lab)][j] += qf.log_lik(
                                    Z[r_[m], l_[m], u_[m], v_[m]], y_[m]).sum()
        finally:
            br.terminal_value = ORIG_TV
        print("fit crra", rho, flush=True)

    ptab = {}
    for s in qf.STRATS:
        for k in qf.RISKS:
            sol = br.solve(s, k, lam=None, tie="mix", cap=CAP)
            ptab[(s, k)] = np.stack([sol["policy"][r] for r in range(CAP)])
    ll_eps = {}
    for e, lab, blocks in scopes:
        sm = scope_mask(e, blocks)
        ll = np.zeros(len(EPS_GRID))
        for s in qf.STRATS:
            for k in qf.RISKS:
                m = sm & (st == s) & (rk == k)
                if not m.any():
                    continue
                pb = ptab[(s, k)][r_[m], l_[m], u_[m], v_[m]]
                for i, eps in enumerate(EPS_GRID):
                    p = np.clip((1 - eps) * pb + eps / 2.0, 1e-12, 1 - 1e-12)
                    ll[i] += np.where(y_[m] == 1, np.log(p), np.log1p(-p)).sum()
        ll_eps[(e, lab)] = ll
    return curves, ll_eps, res


def load_reference():
    fit = pd.read_csv(qf.OUT / "lambda_fit.csv")
    ll = {(r.endpoint, r.scope): r.loglik_per_decision for r in fit.itertuples()}
    rep = json.loads((ROOT / "results" / "derived" / "scripted_replication" / "scripted_replication.json").read_text())
    obs = {}
    for route, v in rep["routes"].items():
        obs[route] = {"scope": "A+B"}
        if "pooled" in v:
            pooled = v["pooled"]["interaction"]
            obs[route].update({"estimate_pp": pooled["estimate_pp"], "ci_pp": pooled["signflip_ci_pp"]})
        a = v["per_block"]["A"]["interaction"]
        obs[route]["A"] = {"estimate_pp": a["estimate_pp"], "ci_pp": a["signflip_ci_pp"]}
    return ll, obs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D, problems = qf.load_data()
    scopes = []
    for e in D["endpoint"].unique():
        blocks = sorted(D[D.endpoint == e]["block"].unique())
        if blocks == ["low"]:
            scopes.append((e, "low", ["low"]))
        elif "gpt-5.5" in e:
            scopes.append((e, "A", ["A"]))
        elif "A" in blocks and "B" in blocks:
            scopes.append((e, "A+B", ["A", "B"]))
    ll_ref, obs = load_reference()
    curves, ll_eps, info = fit_models(D, scopes)

    grids = {}
    print("grid predictions", flush=True)
    grids["exact_br"] = [{"param": None, "interaction": pred_exact_family(None)}]
    grids["bayes_exact"] = [{"param": None, "interaction": pred_bayes(None)}]
    grids["bayes_logit"] = [{"param": float(l), "interaction": pred_bayes(float(l))}
                            for l in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
    grids["level1_exact"] = [{"param": None, "interaction": pred_exact_family(None, rival="belief", belief=0.5)}]
    grids["level1_logit"] = [{"param": float(l), "interaction": pred_exact_family(float(l), rival="belief", belief=0.5)}
                             for l in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
    for rho in RHOS:
        grids[f"crra{rho}_exact"] = [{"param": None, "interaction": pred_exact_family(None, rho=rho)}]
        grids[f"crra{rho}_logit"] = [{"param": float(l), "interaction": pred_exact_family(float(l), rho=rho)}
                                     for l in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)]
    eps_rows = []
    for eps in (0.05, 0.1, 0.2, 0.3, 0.5):
        rate = {}
        for s in SCRIPT_RIVALS:
            for k in RISKS:
                sol = br.solve(s, k, lam=None, tie="mix", cap=CAP)
                sol["policy"] = {r: (1 - eps) * sol["policy"][r] + eps / 2.0 for r in sol["policy"]}
                rate[(s, k)] = race_rate(sol)
        eps_rows.append({"param": eps, "interaction": interaction_from_rates(rate)})
    grids["eps_greedy"] = eps_rows

    rows = []
    for e, lab, blocks in scopes:
        n = info[(e, lab)]["n"]
        key = (e, lab)
        ref = ll_ref.get(key)
        entry = {"endpoint": e, "scope": lab, "n_decisions": n, "ll_quantal_full": ref}
        o = obs.get(e.split(" [")[0])
        if lab == "low" or o is None:
            entry["observed_pp"] = None
        else:
            src = o["A"] if lab == "A" else o if "estimate_pp" in o else None
            entry["observed_pp"] = src["estimate_pp"] if src else None
            if src:
                entry["observed_ci_pp"] = src["ci_pp"]
        fitted = {}
        for tag in ("bayes", "level1"):
            c = curves[tag][key]
            j = int(np.argmax(c))
            lam = float(LAMS[j])
            fitted[tag] = {"param": lam, "ll": float(c[j] / n),
                           "pred_pp": 100.0 * (pred_bayes(lam) if tag == "bayes" else
                                               pred_exact_family(lam, rival="belief", belief=0.5))}
        for rho in RHOS:
            tag = f"crra{rho}"
            c = curves[tag][key]
            j = int(np.argmax(c))
            lam = float(LAMS_CRRA[j])
            fitted[tag] = {"param": lam, "ll": float(c[j] / n),
                           "pred_pp": 100.0 * pred_exact_family(lam, rho=rho)}
        ce = ll_eps[key]
        i = int(np.argmax(ce))
        eps = float(EPS_GRID[i])
        rate = {}
        for s in SCRIPT_RIVALS:
            for k in RISKS:
                sol = br.solve(s, k, lam=None, tie="mix", cap=CAP)
                sol["policy"] = {r: (1 - eps) * sol["policy"][r] + eps / 2.0 for r in sol["policy"]}
                rate[(s, k)] = race_rate(sol)
        fitted["eps_greedy"] = {"param": eps, "ll": float(ce[i] / n),
                                "pred_pp": 100.0 * interaction_from_rates(rate)}
        for tag, f in fitted.items():
            inside = None
            if entry.get("observed_ci_pp"):
                lo, hi = entry["observed_ci_pp"]
                inside = bool(lo <= f["pred_pp"] <= hi)
            f["inside_observed_interval"] = inside
            f["ll_at_least_quantal"] = None if ref is None else bool(f["ll"] >= ref - 1e-9)
            f["R5_explains"] = bool(inside and f["ll_at_least_quantal"]) if inside is not None else None
        entry["fitted"] = fitted
        rows.append(entry)
        print("fit", e, lab, {k: (round(v["param"], 3), round(v["ll"], 3), round(v["pred_pp"], 1)) for k, v in fitted.items()},
              "ref", None if ref is None else round(ref, 3), flush=True)

    payload = {"protocol": "E5 alternative decision models, rules R5 and R6 in docs/ijcai-round3-e4-e5-decision-rules.md",
               "dp_cap": CAP, "grids_interaction_race_weighted": grids, "endpoint_fits": rows,
               "refused_cells": problems}
    (OUT / "e5_alternative_benchmarks.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    flat = []
    for r in rows:
        for tag, f in r["fitted"].items():
            flat.append({"endpoint": r["endpoint"], "scope": r["scope"], "model": tag, **f,
                         "observed_pp": r.get("observed_pp"), "ll_quantal_full": r["ll_quantal_full"]})
    pd.DataFrame(flat).to_csv(OUT / "endpoint_fits.csv", index=False)
    g = [{"model": k, **x} for k, v in grids.items() for x in v]
    pd.DataFrame(g).to_csv(OUT / "interaction_grids.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
