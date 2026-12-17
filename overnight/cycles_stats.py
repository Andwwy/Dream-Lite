"""Reads the dream-cycle runs (dreamlite/cycles.py) by the rules in POD_LOG.md, 2026-12-17.

  python overnight/cycles_stats.py --dir results/gcp            # folder with results/ and outputs/ from the bucket
MATH test, greedy, the 4,500 problems outside MATH-500. "After cycle c" is the model a seed holds when cycle c is over: if the
cycle was dropped that is the earlier model, so a dropped cycle counts as no change and not as a missing run.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from consolidate_stats import M500, fmt

KEEP = [i for i in range(5000) if i not in M500]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", default="cot")
    a = ap.parse_args(argv)
    D = Path(a.dir)

    def scores(tag):
        rows = [json.loads(l) for l in (D / "outputs" / f"{tag}.mathtest.jsonl").read_text().splitlines()]
        assert len(rows) == 5000, (tag, len(rows))
        return (np.array([float(rows[i]["correct"]) for i in KEEP]), 100 * np.mean([rows[i]["pred"] is None for i in KEEP]),
                np.median([len(rows[i]["text"]) for i in KEEP]))

    logs = {}
    for p in sorted((D / "results").glob(f"{a.name}_s*.cycles.json")):
        logs[int(p.name.split("_s")[1].split(".")[0])] = json.loads(p.read_text())
    n_cycles = max(r["cycle"] for l in logs.values() for r in l)
    held = {s: {r["cycle"]: r for r in l if "ended" in r} for s, l in logs.items()}        # {seed: {cycle: its last record}}
    base, prompt = scores("cycles_base"), scores("cycles_prompt")
    arms, out = {}, {}

    print("| seed | " + " | ".join(f"after cycle {c}" for c in range(1, n_cycles + 1)) + " |\n|" + "---|" * (n_cycles + 1))
    for c in range(1, n_cycles + 1):
        arms[c] = {s: scores(h[c]["best"]) for s, h in held.items() if c in h}
    for s, h in held.items():
        cell = lambda c: "not run" if c not in h else (f"{100 * arms[c][s][0].mean():.1f} "
                                                       f"({'kept ' + h[c]['best'] if h[c]['kept'] else 'dropped'}; {h[c]['ended']})")
        print(f"| {s} | " + " | ".join(cell(c) for c in range(1, n_cycles + 1)) + " |")

    print("\n| model | seeds | MATH 4,500 | against untrained | no answer | median characters |\n|---|---|---|---|---|---|")
    line = lambda n, k, x, d, r: print(f"| {n} | {k} | {100 * x.mean():.1f} | {d} | {np.mean([i[1] for i in r]):.1f}% | "
                                       f"{np.mean([i[2] for i in r]):.0f} |")
    b, p = base[0][None], prompt[0][None]
    line("untrained", "", b, "", [base]); line("untrained, told to think step by step", "", p, fmt(p, b, False), [prompt])
    for c, arm in arms.items():
        x = np.stack([v[0] for v in arm.values()])
        line(f"after cycle {c}", len(x), x, fmt(x, b, False), list(arm.values()))
        out[c] = x
        print(f"|   ... against the step-by-step prompt | | | {fmt(x, p, False)} | | |")
    for c in range(2, n_cycles + 1):
        both = [s for s in arms[c] if s in arms[c - 1]]
        x, y = (np.stack([arms[k][s][0] for s in both]) for k in (c, c - 1))
        print(f"\ncycle {c} - cycle {c - 1}, paired over {len(both)} seeds: {fmt(x, y, True)}"
              f"; kept in {sum(held[s][c]['kept'] for s in both)}; per seed {np.round(100 * (x - y).mean(1), 1).tolist()}")

    print("\nCurve, no choosing involved: mean over seeds at each quiz (all 5,000 problems)")
    pts = defaultdict(list)
    for l in logs.values():
        for r in l:
            if "step" in r:
                pts[r["cycle"], r["problems"]].append((r["quiz"], r["mathtest"]))
    print("| cycle | problems | seeds | quiz | MATH 5,000 |\n|---|---|---|---|---|")
    for (c, n), v in sorted(pts.items()):
        q, m = np.mean(v, 0)
        print(f"| {c} | {n} | {len(v)} | {q:.1f} | {m:.1f} |")
    return arms


if __name__ == "__main__":
    main()
