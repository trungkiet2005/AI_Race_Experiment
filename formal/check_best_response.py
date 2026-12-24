"""Exact-fraction best response against the four scripted rivals (independent of scripts/).
Run: python3 -I formal/check_best_response.py"""
from fractions import Fraction as F
from functools import lru_cache

PAY = {(0, 0): F(1), (0, 1): F(3, 5), (1, 0): F(12, 5), (1, 1): F(2)}
CAP, STOP = 100, F(1, 5)


def rival(s, r, last):
    if s in ("AS", "AU"):
        return int(s == "AU")
    if r == 0:
        return int(s == "CAS")
    return last


def solve(s, risk):
    def end(r, u, v, stage):
        mine, other = r + F(u, 2), r + F(v, 2)
        prize = 100 if mine > other else 50 if mine == other else 0
        return (stage + prize) * (1 - risk * F(u, r)) if mine >= other else stage

    def stop_p(r):
        return F(1) if r >= CAP else STOP if r >= 5 else F(0)

    @lru_cache(None)
    def value(r, u, v, last, stage):
        p = stop_p(r) if r else 0
        out = p * end(r, u, v, stage) if p else 0
        if p < 1:
            out += (1 - p) * max(q(r, u, v, last, stage))
        return out

    def q(r, u, v, last, stage):
        b = rival(s, r, last)
        return [value(r + 1, u + a, v + b, a, stage + PAY[(a, b)]) for a in (0, 1)]

    mass = {(0, 0, 0, F(0)): F(1)}
    moves = rounds = mean = F(0)
    for r in range(CAP):
        rounds += sum(mass.values())
        new = {}
        for (u, v, last, stage), m in mass.items():
            qs, qu = q(r, u, v, last, stage)
            pu = F(int(qu > qs)) if qu != qs else F(1, 2)
            moves += m * pu
            b = rival(s, r, last)
            for a, pa in ((0, 1 - pu), (1, pu)):
                if pa:
                    k = (u + a, v + b, a, stage + PAY[(a, b)])
                    new[k] = new.get(k, 0) + m * pa
        n = r + 1
        p = stop_p(n)
        mean += sum(m * p * F(u, n) for (u, _, _, _), m in new.items())
        mass = {k: m * (1 - p) for k, m in new.items() if p < 1}
    path, dist = [], {(0, 0, 0, F(0)): F(1)}
    for r in range(CAP):
        rate, new = F(0), {}
        for (u, v, last, stage), m in dist.items():
            qs, qu = q(r, u, v, last, stage)
            pu = F(int(qu > qs)) if qu != qs else F(1, 2)
            rate += m * pu
            b = rival(s, r, last)
            for a, pa in ((0, 1 - pu), (1, pu)):
                if pa:
                    k = (u + a, v + b, a, stage + PAY[(a, b)])
                    new[k] = new.get(k, 0) + m * pa
        path.append(rate)
        dist = new
    return moves / rounds, mean, path


res = {(s, k): solve(s, F(k, 10)) for s in ("AS", "CS", "CAS", "AU") for k in (1, 6, 9)}
for (s, k), (pooled, mean, _) in res.items():
    print(f"{s:3s} risk 0.{k}: pooled {100*float(pooled):6.2f}  race-mean {100*float(mean):6.2f}")
for i, name in enumerate(("pooled", "race-mean")):
    d = {k: res[("AU", k)][i] - res[("AS", k)][i] for k in (1, 6, 9)}
    print(f"{name:9s} AU-AS: {[round(100*float(d[k]), 2) for k in (1, 6, 9)]}  "
          f"interaction(0.9-0.1) {100*float(d[9]-d[1]):+.2f}")
