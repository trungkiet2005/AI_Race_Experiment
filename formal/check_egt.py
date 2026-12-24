"""Independent rebuild of the five-strategy game: exact reference payoffs, fixation by the product
formula, stationary law by the Markov chain tree theorem. Run: python3 -I formal/check_egt.py"""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import mpmath as mp

mp.mp.dps = 60
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/derived/egt_llm_population"
SCR = ("AS", "AU", "CS", "CAS")
NAMES = SCR + ("L",)
PAY = {(0, 0): F(1), (0, 1): F(3, 5), (1, 0): F(12, 5), (1, 1): F(2)}
SLUG = {"Gemini 3 Flash": "gemini-3-flash-preview", "GPT-5.4": "gpt-5.4-2026-03-05",
        "GPT-5.5": "gpt-5.5-2026-04-23", "Claude Sonnet 5": "claude-sonnet-5-default",
        "Claude Opus 5": "claude-opus-5-default"}
HOR = {w: F(1, 5) * F(4, 5) ** (w - 5) for w in range(5, 100)}
HOR[100] = F(4, 5) ** 95


def move(s, t, opp_prev):
    if s in ("AS", "AU"):
        return int(s == "AU")
    return int(s == "CAS") if t == 0 else opp_prev


def scripted(a, b):
    ha, hb, win, stage = [], [], {}, F(0)
    u = v = 0
    for t in range(100):
        x = move(a, t, hb[-1] if hb else 0)
        y = move(b, t, ha[-1] if ha else 0)
        ha.append(x); hb.append(y); u += x; v += y; stage += PAY[(x, y)]
        win[t + 1] = (stage, u, v)
    total = [F(0), F(0)]
    for w, pw in HOR.items():
        s, u, v = win[w]
        prize = 100 if u > v else 50 if u == v else 0
        total[0] += pw * (s + prize)
        total[1] += pw * (s + prize) * F(u, w) * (u >= v)
    return total


BASE = {(a, b): scripted(a, b) for a in SCR for b in SCR}


def terms(row, seat):
    a = float(row[f"player_{seat+1}_stage_payoff"]) + float(row[f"player_{seat+1}_prize"])
    c = a * float(row[f"player_{seat+1}_unsafe_frequency"]) if float(row[f"player_{seat+1}_prize"]) else 0
    return a, c


def matrix(name, r):
    slug, tag, p = SLUG[name], f"{r:.1f}".replace(".", "p"), r
    M = {k: mp.mpf((v[0] - F(str(r)) * v[1]).numerator) / (v[0] - F(str(r)) * v[1]).denominator
         for k, v in BASE.items()}
    mean = lambda ts: mp.fsum(a - p * c for a, c in ts) / len(ts)
    for x in SCR:
        path = ROOT / f"results/frontier/scripted_opponent_campaign/{x}_risk{tag}/{slug}/races.csv"
        rows = list(csv.DictReader(path.open()))
        M[("L", x)] = mean([terms(w, int(w["route_seat"])) for w in rows])
        M[(x, "L")] = mean([terms(w, 1 - int(w["route_seat"])) for w in rows])
    base = next((ROOT / f"results/frontier/baseline_campaign_v6/ai-race-baseline/3/{slug}").iterdir())
    rows = [w for w in csv.DictReader((base / "results/ai_race_baseline/races.csv").open())
            if abs(float(w["max_private_risk"]) - r) < 1e-9]
    M[("L", "L")] = mean([terms(w, s) for w in rows for s in (0, 1)])
    uself = sum(int(w["player_1_unsafe_count"]) + int(w["player_2_unsafe_count"]) for w in rows) \
        / (2 * sum(int(w["n_rounds"]) for w in rows))
    return M, uself


def fixation(M, m, r, beta, Z=100):
    total, prod = mp.mpf(1), mp.mpf(1)
    for j in range(1, Z):
        fm = ((j - 1) * M[(m, m)] + (Z - j) * M[(m, r)]) / (Z - 1)
        fr = (j * M[(r, m)] + (Z - j - 1) * M[(r, r)]) / (Z - 1)
        prod *= mp.exp(-beta * (fm - fr))
        total += prod
    return 1 / total


def stationary(M, names, beta):
    rate = {(a, b): fixation(M, b, a, beta) for a in names for b in names if a != b}
    weight = {}
    for root in names:
        others = [n for n in names if n != root]
        acc = mp.mpf(0)
        for parents in product(names, repeat=len(others)):
            tree = dict(zip(others, parents))
            ok = True
            for n in others:
                seen = set()
                while ok and n != root:
                    ok = n not in seen
                    seen.add(n)
                    n = tree[n]
            if ok:
                acc += mp.fprod(rate[(c, q)] for c, q in tree.items())
        weight[root] = acc
    tot = mp.fsum(weight.values())
    return {n: weight[n] / tot for n in names}


worst_pay = 0
for row in csv.DictReader((OUT / "payoff_matrices.csv").open()):
    M, _ = matrix(row["endpoint"], float(row["risk"]))
    worst_pay = max(worst_pay, abs(M[(row["row"], row["col"])] - float(row["payoff"])))
print("largest payoff-matrix difference:", mp.nstr(worst_pay, 3))

unsafe = {"AS": 0, "AU": 1, "CS": 0, "CAS": 1}
worst_share = worst_rate = 0
rows = list(csv.DictReader((OUT / "stationary.csv").open()))
for row in rows:
    M, uself = matrix(row["endpoint"], float(row["risk"]))
    beta = mp.mpf(row["beta"])
    five = stationary(M, NAMES, beta)
    four = stationary(M, SCR, beta)
    with_l = sum(five[n] * (uself if n == "L" else unsafe[n]) for n in NAMES)
    without = sum(four[n] * unsafe[n] for n in SCR)
    worst_share = max([worst_share] + [abs(five[n] - float(row[f"share_{n}"])) for n in NAMES])
    worst_rate = max(worst_rate, abs(with_l - float(row["unsafe_with_L"])),
                     abs(without - float(row["unsafe_without_L"])))
    if row["risk"] == "0.9":
        print(f"  {row['endpoint']:16s} beta {row['beta']:4s} unsafe {100*float(without):5.1f} -> "
              f"{100*float(with_l):5.1f}  delta {100*float(with_l-without):+.1f}")
print(f"{len(rows)} stationary rows: largest share diff {mp.nstr(worst_share, 3)}, "
      f"largest unsafe-rate diff {mp.nstr(worst_rate, 3)}")


def four_unsafe(p, beta):
    f = F(str(p))
    M = {k: mp.mpf((v[0] - f * v[1]).numerator) / (v[0] - f * v[1]).denominator for k, v in BASE.items()}
    st = stationary(M, SCR, mp.mpf(beta))
    return st["AU"] + st["CAS"]


for beta in ("2", "0.01"):
    lo, hi = 0.1, 0.9
    for _ in range(14):
        mid = round((lo + hi) / 2, 8)
        lo, hi = (mid, hi) if four_unsafe(mid, beta) > 0.5 else (lo, mid)
    print(f"reference game crosses 50% unsafe at p = {lo:.3f} (beta {beta})")
