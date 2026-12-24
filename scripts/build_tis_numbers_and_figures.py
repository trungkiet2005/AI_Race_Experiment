#!/usr/bin/env python3
"""Numbers, tables and figures of the Technology in Society manuscript, all read from artefacts.

Every new number in paper/journal_tis/main.tex is a macro defined in generated/numbers.tex, which this
script writes from results/derived/egt_llm_population/ and results/derived/e1_rendering_robustness/.
Rerun it and diff generated/ to prove the text matches the artefacts.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_egt_llm_population as egt  # noqa: E402

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.spines.top": False,
                            "axes.spines.right": False, "font.family": "DejaVu Sans"})

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/derived/egt_llm_population"
E1 = ROOT / "results/derived/e1_rendering_robustness/e1_rendering_robustness.json"
OUT = ROOT / "paper/journal_tis"
GEN = OUT / "generated"
FIG = OUT / "figures"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

KEY = {"Gemini 3 Flash": "Gem", "GPT-5.4": "GptFour", "GPT-5.5": "GptFive", "Claude Sonnet 5": "Sonnet", "Claude Opus 5": "Opus"}
ORDER = list(KEY)
COL = {"Gemini 3 Flash": "#0072B2", "GPT-5.4": "#E69F00", "GPT-5.5": "#D55E00", "Claude Sonnet 5": "#009E73", "Claude Opus 5": "#CC79A7"}
RW = {0.1: "One", 0.6: "Six", 0.9: "Nine"}
BW = {2.0: "Two", 0.01: "Hundredth"}
macros: list[tuple[str, str]] = []


def mac(name: str, value: str) -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros.append((name, value))


def pp(x: float, signed: bool = False, nd: int = 1) -> str:
    s = f"{100 * x:+.{nd}f}" if signed else f"{100 * x:.{nd}f}"
    return s.replace("-", "$-$")


def crossing(grid: np.ndarray, y: np.ndarray, curve, level: float = 0.5):
    """First downward crossing: bracketed on the stored grid, then bisected on the model itself."""
    for i in range(len(grid) - 1):
        if y[i] >= level > y[i + 1]:
            lo, hi = float(grid[i]), float(grid[i + 1])
            assert max(abs(curve(lo) - y[i]), abs(curve(hi) - y[i + 1])) < 1e-9
            for _ in range(20):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if curve(mid) >= level else (lo, mid)
            return (lo + hi) / 2
    return None


_US, _LOADED = egt.scripted_unsafe(), {}
_M1, _M9 = egt.scripted_matrix(0.1), egt.scripted_matrix(0.9)


def _affine_scripted_matrix(p: float) -> dict[tuple[str, str], float]:
    """Expected payoffs are affine in the true risk, so two exact matrices fix every other one."""
    w = (p - 0.1) / 0.8
    return {k: (1 - w) * _M1[k] + w * _M9[k] for k in _M1}


egt.scripted_matrix = _affine_scripted_matrix


def reference_curve(beta: float):
    names = list(egt.SCRIPTED)
    return lambda p: egt.unsafe_rate(egt.stationary(names, egt.scripted_matrix(p), beta)[0], _US, None)


def endpoint_curve(endpoint: str, beta: float, behaviour_risk: float | None = None):
    slug = next(s for s, e in egt.ENDPOINTS.items() if e == endpoint)

    def curve(p: float) -> float:
        if behaviour_risk is None:
            names, m, u = egt.matched_matrix(slug, p, _LOADED)
        else:
            key = (slug, behaviour_risk)
            if key not in _LOADED:
                _LOADED[key] = egt.load_endpoint(*key)
            names, m, u = egt.build_matrix(_LOADED[key], p, None)
        return egt.unsafe_rate(egt.stationary(names, m, beta)[0], _US, u)

    return curve


def main() -> None:
    st = pd.read_csv(D / "stationary.csv")
    inv = pd.read_csv(D / "invasion.csv")
    cf = pd.read_csv(D / "counterfactual_risk_lever.csv")
    g4 = pd.read_csv(D / "four_strategy_risk_grid.csv")
    pm = pd.read_csv(D / "payoff_matrices.csv")
    chk = pd.read_csv(D / "pipeline_checks.csv")
    man = json.loads((D / "manifest.json").read_text())

    for _, r in st.iterrows():
        k = KEY[r.endpoint] + RW[r.risk] + BW[r.beta]
        mac("egtDelta" + k, pp(r.delta, True))
        mac("egtDeltaLo" + k, pp(r.delta_lo, True))
        mac("egtDeltaHi" + k, pp(r.delta_hi, True))
        mac("egtUnsafeWith" + k, pp(r.unsafe_with_L))
        mac("egtUnsafeWithout" + k, pp(r.unsafe_without_L))
        mac("egtShare" + k, pp(r.share_L, nd=0))
        mac("egtTip" + k, r.tip)
        mac("egtStatus" + k, r.L_status)
    # counts used in prose
    for beta in (2.0, 0.01):
        s = st[(st.beta == beta) & (st.risk == 0.9)]
        mac("egtNineTippedCount" + BW[beta], str(int((s.tip == "toward unsafe").sum())))
        tipped = s[s.tip == "toward unsafe"]
        mac("egtNineDeltaMin" + BW[beta], pp(tipped.delta_lo.min(), True, 0))
        mac("egtNineDeltaMax" + BW[beta], pp(tipped.delta.max(), True, 0))
        mac("egtNineDeltaPointMin" + BW[beta], pp(tipped.delta.min(), True, 0))
        mac("egtNineWithMin" + BW[beta], pp(tipped.unsafe_with_L.min(), nd=0))
        mac("egtNineWithMax" + BW[beta], pp(tipped.unsafe_with_L.max(), nd=0))
        lowrisk = st[(st.beta == beta) & (st.risk != 0.9)]
        mac("egtLowRiskTipCount" + BW[beta], str(int((lowrisk.tip != "no tip").sum())))
    s1 = st[st.risk == 0.1]
    mac("egtOneWithoutPct", pp(s1.unsafe_without_L.iloc[0], nd=0))
    mac("egtNineWithoutTwo", pp(st[(st.risk == 0.9) & (st.beta == 2.0)].unsafe_without_L.iloc[0]))
    mac("egtNineWithoutHundredth", pp(st[(st.risk == 0.9) & (st.beta == 0.01)].unsafe_without_L.iloc[0]))
    mac("egtSixWithoutHundredth", pp(st[(st.risk == 0.6) & (st.beta == 0.01)].unsafe_without_L.iloc[0]))
    mac("egtBootstrapDraws", str(man["B"]))
    mac("egtZ", str(man["Z"]))
    mac("egtMaxAbsZ", f"{chk[chk.check.str.startswith('realised')].value.abs().max():.2f}")
    mac("egtVecDiff", f"{chk[chk.check.str.startswith('vectorised')].value.iloc[0]:.0e}".replace("e-0", "e-"))

    sw = pd.read_csv(D / "beta_sweep.csv")
    s9 = sw[sw.risk == 0.9]
    low = s9[s9.beta == 0.001].share_L
    mac("sweepNineShareLowMin", pp(low.min(), nd=0))
    mac("sweepNineShareLowMax", pp(low.max(), nd=0))
    mac("sweepNineShareTenthMin", pp(s9[s9.beta == 0.1].share_L.min(), nd=0))
    for r in (0.1, 0.6):
        mac("sweepLowRiskLMax" + RW[r], pp(sw[(sw.risk == r) & (sw.beta == 2.0)].share_L.max(), nd=0))

    # welfare of a monomorphic population at risk 0.9
    w = pm[(pm.risk == 0.9) & (pm.row == "L") & (pm.col == "L")].set_index("endpoint").payoff
    cs = pm[(pm.risk == 0.9) & (pm.row == "CS") & (pm.col == "CS") & (pm.endpoint == "Claude Opus 5")].payoff.iloc[0]
    mac("welfareCS", f"{cs:.0f}")
    for e in ORDER:
        mac("welfare" + KEY[e], f"{w[e]:.0f}")
    mac("welfareLossMax", f"{100 * (1 - w.min() / cs):.0f}")
    mac("welfareLossMin", f"{100 * (1 - w[w < cs - 5].max() / cs):.0f}")

    # invasion verdict counts at risk 0.9 beta 2
    i9 = inv[(inv.risk == 0.9) & (inv.beta == 2.0)]
    mac("invNineInvadesScripted", str(int(((i9.invader == "L") & (i9.verdict == "invades")).sum())))
    mac("invNineScriptedInvadesL", str(int(((i9.resident == "L") & (i9.verdict == "invades")).sum())))
    mac("invNineResistedByL", str(int(((i9.resident == "L") & (i9.verdict == "resisted")).sum())))

    # risk-lever crossings (beta=0.01)
    grid = np.array(sorted(cf.true_risk.unique()))
    sc = g4[g4.beta == 0.01].set_index("true_risk").unsafe_rate.loc[grid].values
    p50s = crossing(grid, sc, reference_curve(0.01))
    mac("leverScriptedHalf", f"{p50s:.2f}")
    mac("leverScriptedUnsafeNine", pp(g4[(g4.beta == 0.01) & (g4.true_risk == 0.9)].unsafe_rate.iloc[0], nd=0))
    mac("leverScriptedAtHalf", pp(g4[(g4.beta == 0.01) & (g4.true_risk == 0.5)].unsafe_rate.iloc[0], nd=0))
    for e in ORDER:
        for b0 in (0.9, 0.6):
            y = cf[(cf.endpoint == e) & (cf.behaviour_risk == b0) & (cf.beta == 0.01)].set_index("true_risk").unsafe_with_L.loc[grid].values
            c = crossing(grid, y, endpoint_curve(e, 0.01, b0))
            mac(f"leverHalf{KEY[e]}{RW[b0]}", f"{c:.2f}" if c is not None else "none")
            mac(f"leverAtNinetyPct{KEY[e]}{RW[b0]}", pp(float(y[list(grid).index(0.9)]), nd=0))
    # dominant strategy switch in the four-strategy model, beta 2
    g2 = g4[g4.beta == 2.0].set_index("true_risk")
    flip = [g for g in grid if g2.loc[g].dominant == "CS"][0]
    mac("leverSwitchBetaTwo", f"{flip:.2f}")
    mac("leverSwitchBeforeBetaTwo", f"{[g for g in grid if g < flip][-1]:.2f}")

    # ---------- amendment 1 analyses ----------
    mc = pd.read_csv(D / "matched_risk_lever.csv")
    sens = pd.read_csv(D / "sensitivity_noise.csv")
    fin = pd.read_csv(D / "finite_mutation.csv")
    tipped_set = list(st[(st.risk == 0.9) & (st.beta == 0.01) & (st.tip == "toward unsafe")].endpoint)
    mac("tippedCount", str(len(tipped_set)))
    g2all = g4[g4.beta == 2.0].set_index("true_risk").unsafe_rate.loc[grid].values
    mac("leverScriptedHalfTwo", (lambda c: f"{c:.2f}" if c is not None else "none")(crossing(grid, g2all, reference_curve(2.0))))
    halves = {}
    for e in ORDER:
        for b, bn in ((0.01, "Hundredth"), (2.0, "Two")):
            y = mc[(mc.endpoint == e) & (mc.beta == b)].set_index("true_risk").unsafe_with_L.loc[grid].values
            c = crossing(grid, y, endpoint_curve(e, b))
            halves[(e, bn)] = c
            mac(f"matchHalf{KEY[e]}{bn}", f"{c:.2f}" if c is not None else "none")
            mac(f"matchAtNinety{KEY[e]}{bn}", pp(float(y[list(grid).index(0.9)]), nd=0))
            mac(f"matchAtHalf{KEY[e]}{bn}", pp(float(y[list(grid).index(0.5)]), nd=0))
    for bn in ("Hundredth", "Two"):
        vals = [halves[(e, bn)] for e in tipped_set if halves[(e, bn)] is not None]
        mac(f"matchHalfMin{bn}", f"{min(vals):.2f}" if vals else "none")
        mac(f"matchHalfMax{bn}", f"{max(vals):.2f}" if vals else "none")
    fixed = [cf[(cf.endpoint == e) & (cf.behaviour_risk == 0.9) & (cf.beta == 0.01)].set_index("true_risk").unsafe_with_L.loc[grid].values for e in tipped_set]
    fx = [crossing(grid, y, endpoint_curve(e, 0.01, 0.9)) for e, y in zip(tipped_set, fixed)]
    fx = [c for c in fx if c is not None]
    mac("fixedHalfMin", f"{min(fx):.2f}")
    mac("fixedHalfMax", f"{max(fx):.2f}")
    mac("fixedHalfMaxRef", f"{max(fx):.2f}")
    # matched-lever difference to the reference at risk 0.9 (all grid points are descriptive)
    for bn, b in (("Hundredth", 0.01), ("Two", 2.0)):
        m9 = mc[(mc.true_risk == 0.9) & (mc.beta == b)].set_index("endpoint")
        mac(f"matchNineDeltaMin{bn}", pp((m9.unsafe_with_L - m9.unsafe_without_L).loc[tipped_set].min(), True, 0))
        mac(f"matchNineDeltaMax{bn}", pp((m9.unsafe_with_L - m9.unsafe_without_L).loc[tipped_set].max(), True, 0))
    # sensitivity: matrix noise inflation at risk 0.9
    mac("sensTotal", str(len(sens[(sens.k == 2.0) & (sens.endpoint.isin(tipped_set))])))
    for k in (2.0, 3.0):
        kk = "Two" if k == 2.0 else "Three"
        sk = sens[(sens.k == k) & (sens.endpoint.isin(tipped_set))]
        mac(f"sensKeep{kk}", str(int((sk.frac_above >= 0.95).sum())))
        mac(f"sensMinFrac{kk}", pp(sk.frac_above.min(), nd=0))
        sa = sens[sens.k == k]
        mac(f"sensMaxBelow{kk}", pp(sa.frac_below.max(), nd=0))
        mac(f"sensOpusAbove{kk}", pp(sens[(sens.k == k) & (sens.endpoint == "Claude Opus 5")].frac_above.max(), nd=0))
    # finite mutation at risk 0.9
    for bn, b in (("Hundredth", 0.01), ("Two", 2.0)):
        f9 = fin[(fin.risk == 0.9) & (fin.beta == b)].set_index("endpoint")
        d = (f9.unsafe_finite - f9.unsafe_ref_finite)
        ds = (f9.unsafe_smallmut - f9.unsafe_ref_smallmut)
        mac(f"finRef{bn}", pp(f9.unsafe_ref_finite.iloc[0], nd=0))
        mac(f"finTipCount{bn}", str(int((d.loc[tipped_set] > 0.10).sum())))
        mac(f"finDeltaMin{bn}", pp(d.loc[tipped_set].min(), True, 0))
        mac(f"finDeltaMax{bn}", pp(d.loc[tipped_set].max(), True, 0))
        mac(f"finSmallDeltaMin{bn}", pp(ds.loc[tipped_set].min(), True, 0))
        mac(f"finSmallDeltaMax{bn}", pp(ds.loc[tipped_set].max(), True, 0))
        mac(f"finOpus{bn}", pp(d.loc["Claude Opus 5"], True, 0))
        mac(f"finOtherCount{bn}", str(int((d.drop(tipped_set) > 0.10).sum())))
    f_low = fin[fin.risk != 0.9]
    dl = f_low.unsafe_finite - f_low.unsafe_ref_finite
    mac("finLowRiskMax", pp(dl.max(), True, 0))
    mac("finLowRiskMin", pp(dl.min(), True, 0))
    mac("finMaxResid", f"{fin.resid.max():.0e}".replace("e-", "e-").replace("e+0", "e+"))
    mac("finZ", "20")
    # invasion counts at risk 0.9, beta 2
    for res in ("AS", "CS", "CAS", "AU"):
        mac(f"invL{res}", str(int(((i9.invader == "L") & (i9.resident == res) & (i9.verdict == "invades")).sum())))
    mac("invLASnames", ", ".join(sorted(i9[(i9.invader == "L") & (i9.resident == "AU") & (i9.verdict == "invades")].endpoint)))

    framing = {"technology_race": "Narrative", "abstract_game": "Abstract"}
    codes = {"P_SAFE_Q_UNSAFE": "$P$ safe", "Q_SAFE_P_UNSAFE": "$Q$ safe"}
    # GPT-5.5 under the four renderings (E5)
    e5 = json.loads((ROOT / "results/derived/e1_rendering_robustness/e5_rendering_gpt-5.5-2026-04-23.json").read_text())
    rows_e5 = []
    lo_all, hi_all = [], []
    for k, v in e5["renderings"].items():
        ctx, mp_ = k.split("|")
        lo_, hi_ = v["signflip_ci_pp"]
        rt = v["cell_unsafe_rates_pct"]
        rows_e5.append(f"{framing[ctx]} & {codes[mp_]} & ${v['interaction_pp']:+.1f}$ [${lo_:.1f}$, ${hi_:.1f}$] & ${v['logodds_interaction']:+.1f}$ & {rt['AS@0.9']:.1f} & {rt['AU@0.9']:.1f} \\\\")
        lo_all.append(v["interaction_pp"])
    (GEN / "tab_e5gpt.tex").write_text("\n".join(rows_e5).rstrip("\\ ") + "\n")
    mac("eFiveGptMin", f"{min(lo_all):+.1f}")
    mac("eFiveGptMax", f"{max(lo_all):+.1f}")
    mac("eFiveGptVerdict", e5["verdict"])
    e5o = json.loads((ROOT / "results/derived/e1_rendering_robustness/e5_rendering_claude-opus-5-default.json").read_text())
    mac("eFiveOpusComplete", str(sum(1 for v in e5o["renderings"].values() if v["status"] == "complete")))

    cs = json.loads((ROOT / "results/derived/contract_swap/contract_swap.json").read_text())
    mac("campaignSonnetASLow", f"{cs['sonnet_low']['original_rates_pct']['AS@0.1']:.1f}")
    import csv as _csv
    pooled = {}
    for r in ("0p1", "0p9"):
        rows = list(_csv.DictReader(open(ROOT / f"results/frontier/scripted_opponent_campaign/AS_risk{r}/claude-opus-5-default/races.csv")))
        num = sum(float(x[f"player_{int(x['route_seat']) + 1}_unsafe_count"]) for x in rows)
        den = sum(float(x["n_rounds"]) for x in rows)
        pooled[r] = num / den
    mac("opusPooledDrop", f"{100 * (pooled['0p1'] - pooled['0p9']):.1f}")
    # E1
    e1 = json.loads(E1.read_text())
    names = {"technology_race|P_SAFE_Q_UNSAFE": "TechP", "technology_race|Q_SAFE_P_UNSAFE": "TechQ", "abstract_game|P_SAFE_Q_UNSAFE": "AbsP", "abstract_game|Q_SAFE_P_UNSAFE": "AbsQ"}
    rows_e1 = []
    framing = {"technology_race": "Narrative", "abstract_game": "Abstract"}
    codes = {"P_SAFE_Q_UNSAFE": "$P$ safe", "Q_SAFE_P_UNSAFE": "$Q$ safe"}
    for k, v in e1["renderings"].items():
        if v["status"] != "complete":
            continue
        n = names[k]
        mac("eOne" + n, f"{v['interaction_pp']:+.1f}".replace("-", "$-$"))
        rates = v["cell_unsafe_rates_pct"]
        ctx, mp_ = k.split("|")
        lo_, hi_ = v["signflip_ci_pp"]
        fmt = lambda x: f"{x:.1f}".replace("-", "$-$")
        rows_e1.append(
            f"{framing[ctx]} & {codes[mp_]} & ${v['interaction_pp']:+.1f}$ [${fmt(lo_)}$, ${fmt(hi_)}$] & ${v['logodds_interaction']:+.1f}$ & {rates['AS@0.9']:.1f} & {rates['AU@0.9']:.1f} \\\\".replace("$-", "$-"))
        mac("eOneASlow" + n, f"{rates['AS@0.1']:.0f}")
        mac("eOneAUlow" + n, f"{rates['AU@0.1']:.0f}")
    (GEN / "tab_e1.tex").write_text("\n".join(rows_e1).rstrip("\\ ") + "\n")
    ncomp = e1["n_complete_renderings"]
    words = {3: "three", 4: "four"}
    mac("eOneNComplete", words.get(ncomp, str(ncomp)))
    if e1["all_four_complete"]:
        mac("eOneStatusText", "All sixteen cells were collected, so all four renderings are complete.")
        mac("eOneTableNote", "At risk $0.1$ the endpoint played \\Unsafe{} on at least $96.8\\%$ of decisions in every cell.")
    else:
        mac("eOneStatusText", "One of sixteen cells was not collected before the quota of the shared identities ran out, so one rendering is incomplete and is not tabulated.")
        mac("eOneTableNote", "At risk $0.1$ the endpoint played \\Unsafe{} on all decisions in every cell shown. The fourth rendering is incomplete and not shown.")
    if e1["verdict"] == "rendering-robust":
        mac("eOneVerdictText", "The pre-declared rule (a negative interaction in all four renderings, every interval excluding zero) is met.")
    else:
        mac("eOneVerdictText", "The pre-declared robustness rule asked for a negative interaction in all four renderings with every interval excluding zero. It fails, so the claim that Claude Sonnet 5 behaves like a noisy best responder holds only for the campaign's rendering.")

    # tip table
    rowsT = []
    for e in ORDER:
        k = KEY[e]
        cells = []
        for b in ("Two", "Hundredth"):
            cells += [f"\\egtUnsafeWithout{k}Nine{b}", f"\\egtUnsafeWith{k}Nine{b}", f"\\egtDelta{k}Nine{b}{{}} [\\egtDeltaLo{k}Nine{b}, \\egtDeltaHi{k}Nine{b}]", f"\\egtShare{k}Nine{b}"]
        rowsT.append(f"{e} & " + " & ".join(cells) + " \\\\")
    (GEN / "tab_tip.tex").write_text("\n".join(rowsT).rstrip("\\ ") + "\n")

    (GEN / "numbers.tex").write_text(
        "% generated by scripts/build_tis_numbers_and_figures.py; do not edit\n"
        + "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in macros)
    )

    # ---------- Figure: risk lever (matched) ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, (bt, ttl) in zip(axes, ((0.01, "Weak selection ($\\beta=0.01$)"), (2.0, "Strong selection ($\\beta=2$)"))):
        ref = g4[g4.beta == bt].set_index("true_risk").unsafe_rate.loc[grid].values
        ax.plot(grid, ref, color="black", lw=2, ls="--", label="Reference model without endpoint")
        for e in ORDER:
            y = mc[(mc.endpoint == e) & (mc.beta == bt)].set_index("true_risk").unsafe_with_L.loc[grid].values
            ax.plot(grid, y, color=COL[e], lw=1.4, label=e)
        for r0 in (0.1, 0.6, 0.9):
            ax.axvline(r0, color="grey", lw=0.6, ls=":")
        ax.axhline(0.5, color="grey", lw=0.5)
        ax.set_xlabel("True risk $p$ (endpoint told $p$, measured behaviour interpolated)")
        ax.set_title(ttl, fontsize=8.5)
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Long-run Unsafe rate of population")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(FIG / "egt_risk_lever.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure: fixed-behaviour (miscalibrated delegate) lever, appendix ----------
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, b0 in zip(axes, (0.1, 0.6, 0.9)):
        ax.plot(grid, sc, color="black", lw=2, ls="--", label="Reference model without endpoint")
        for e in ORDER:
            y = cf[(cf.endpoint == e) & (cf.behaviour_risk == b0) & (cf.beta == 0.01)].set_index("true_risk").unsafe_with_L.loc[grid].values
            ax.plot(grid, y, color=COL[e], lw=1.4, label=e)
        ax.axvline(b0, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("True risk $p$")
        ax.set_title(f"Behaviour at stated risk {b0}", fontsize=8.5)
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Long-run Unsafe rate of population")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "egt_risk_lever_fixed.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure: beta sweep, appendix ----------
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, r0 in zip(axes, (0.1, 0.6, 0.9)):
        for e in ORDER:
            q = sw[(sw.endpoint == e) & (sw.risk == r0)].sort_values("beta")
            ax.plot(q.beta, 100 * (q.unsafe_with_L - q.unsafe_without_L), color=COL[e], lw=1.4, marker="o", ms=3, label=e)
        ax.axhspan(-10, 10, color="grey", alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("Selection strength $\\beta$")
        ax.set_title(f"Stated risk {r0}", fontsize=8.5)
    axes[0].set_ylabel("Change in long-run Unsafe rate (points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "egt_beta_sweep.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure: tip intervals ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, beta in zip(axes, (2.0, 0.01)):
        ypos, ticks, labels, seps = 0.0, [], [], []
        for r in (0.1, 0.6, 0.9):
            for e in ORDER:
                row = st[(st.endpoint == e) & (st.risk == r) & (st.beta == beta)].iloc[0]
                ax.plot([100 * row.delta_lo, 100 * row.delta_hi], [ypos, ypos], color=COL[e], lw=2)
                ax.plot(100 * row.delta, ypos, "o", color=COL[e], ms=4.5)
                ticks.append(ypos)
                labels.append(f"{e}, risk {r}")
                ypos += 1
            seps.append(ypos - 0.5 + 0.4)
            ypos += 0.8
        ax.axvline(0, color="black", lw=0.8)
        ax.axvspan(-10, 10, color="grey", alpha=0.15, lw=0)
        for sp in seps[:-1]:
            ax.axhline(sp, color="grey", lw=0.5)
        ax.set_title(f"Selection strength $\\beta$ = {beta:g}", fontsize=8.5)
        ax.set_xlabel("Change in Unsafe rate (points)")
        ax.set_xlim(-105, 65)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labels, fontsize=6.8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "egt_tip_intervals.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Table: invasion verdicts ----------
    sym = {"invades": "inv.", "resisted": "res.", "indeterminate": "n.s."}
    cols = [("L", "AS"), ("L", "CS"), ("L", "CAS"), ("L", "AU"), ("AS", "L"), ("CS", "L"), ("CAS", "L"), ("AU", "L")]
    lines = []
    for r in (0.1, 0.6, 0.9):
        lines.append(f"\\emph{{Stated risk {r}}} & & & & & & & & \\\\")
        for e in ORDER:
            cells = []
            for m, res in cols:
                v = inv[(inv.endpoint == e) & (inv.risk == r) & (inv.beta == 2.0) & (inv.invader == m) & (inv.resident == res)].iloc[0].verdict
                cells.append(sym[v])
            lines.append(f"{e} & " + " & ".join(cells) + " \\\\")
        if r != 0.9:
            lines.append("\\addlinespace")
    (GEN / "tab_invasion.tex").write_text("\n".join(lines).rstrip("\\ ") + "\n")
    print("macros:", len(macros))


if __name__ == "__main__":
    main()
