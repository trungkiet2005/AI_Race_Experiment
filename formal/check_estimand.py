"""Informed best response on the same estimand and horizons as the observed table (race-mean rate),
plus the race accounting identities. Run: python3 -I formal/check_estimand.py"""
import contextlib, csv, io, json, runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    br = runpy.run_path(str(ROOT / "formal/check_best_response.py"))["res"]
BLOCKS = {"A": "results/frontier/scripted_opponent_campaign",
          "B": "results/frontier/scripted_opponent_replication/block_B"}
ENDPOINTS = ["gemini-3-flash-preview", "gpt-5.4-2026-03-05", "gpt-5.5-2026-04-23",
             "claude-sonnet-5-default", "claude-opus-5-default"]

obs, horizon, bad, total = {}, {}, 0, 0
for block, d in BLOCKS.items():
    for path in (ROOT / d).glob("*_risk*/*/races.csv"):
        strat, tag = path.parent.parent.name.split("_risk")
        k = round(10 * float(tag.replace("p", ".")))
        for row in csv.DictReader(path.open()):
            i = int(row["route_seat"]) + 1
            me, ot, n = f"player_{i}_", f"player_{3 - i}_", int(row["n_rounds"])
            u, v = int(row[me + "unsafe_count"]), int(row[ot + "unsafe_count"])
            mine, other = n + u / 2, n + v / 2
            prize = 100 if mine > other else 50 if mine == other else 0
            total += 1
            bad += (abs(float(row[me + "stage_payoff"]) - (n + 1.4 * u - 0.4 * v)) > 1e-6
                    or float(row[me + "prize"]) != prize
                    or abs(float(row[me + "unsafe_frequency"]) - u / n) > 1e-9)
            obs.setdefault((block, path.parent.name, strat, k), []).append(u / n)
            horizon.setdefault((block, path.parent.name, strat, k), []).append(n)
print(f"accounting identities: {total} races, {bad} violations")

mean = lambda x: sum(x) / len(x)
ref = {key: (float(br[key][0]), float(br[key][1])) for key in br}
for blocks in (("A",), ("A", "B")):
    print("blocks", "+".join(blocks))
    far = {"pooled": 0, "race-mean": 0, "same horizons": 0}
    inter = []
    for e in ENDPOINTS:
        have = [b for b in blocks if (b, e, "AU", 9) in obs and len(obs[(b, e, "AU", 9)]) == 10]
        for k in (1, 6, 9):
            o = mean([mean(obs[(b, e, "AU", k)]) - mean(obs[(b, e, "AS", k)]) for b in have])
            same = mean([mean([sum(br[(s, k)][2][:n]) / n for n in horizon[(b, e, s, k)]]) * sign
                         for b in have for s, sign in (("AU", 1), ("AS", -1))]) * 2
            values = {"pooled": ref[("AU", k)][0] - ref[("AS", k)][0],
                      "race-mean": ref[("AU", k)][1] - ref[("AS", k)][1], "same horizons": float(same)}
            for name, val in values.items():
                far[name] += abs(o - val) * 100 >= 10 - 1e-9
    print("  AU-AS cells >= 10 points from best response (of 15):", far)
record = {}
h = {key: val for key, val in horizon.items() if key[0] in "AB"}
for e in ENDPOINTS:
    for blocks in (("A",), ("B",)):
        b = blocks[0]
        if len(h.get((b, e, "AU", 9), [])) != 10:
            continue
        c = {k: mean([sum(br[("AU", k)][2][:n]) / n for n in h[(b, e, "AU", k)]])
             - mean([sum(br[("AS", k)][2][:n]) / n for n in h[(b, e, "AS", k)]]) for k in (1, 9)}
        record[f"{e} block {b}"] = round(100 * float(c[9] - c[1]), 1)
        print(f"  best-response interaction on realised horizons, {e} block {b}: {100*float(c[9]-c[1]):+.1f}")
(ROOT / "results/derived/best_response/realised_horizon_interaction.json").write_text(json.dumps(record, indent=1) + "\n")
