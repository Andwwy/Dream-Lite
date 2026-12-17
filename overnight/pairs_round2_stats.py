"""Job 190: does a second round of voted/outvoted pairs help? Reading rule in POD_LOG.md, 2026-12-17, written before any result.
  python overnight/pairs_round2_stats.py [--old DIR] [--new DIR] [--r2 r2_pair_s{}_b] [--r1 p10_pair_s{}_b2]
--old holds the earlier jobs' outputs, --new job 190's. Seeds without files are skipped."""
import argparse
import json
from pathlib import Path

import numpy as np

from consolidate_stats import M500, fmt

H = Path(__file__).resolve().parent.parent / "results/overnight_pod/outputs"
ap = argparse.ArgumentParser()
ap.add_argument("--old", type=Path, default=H)
ap.add_argument("--new", type=Path, default=H)
ap.add_argument("--r2", default="r2_pair_s{}_b")
ap.add_argument("--r1", default="p10_pair_s{}_b2")
a = ap.parse_args()
keep = [i for i in range(5000) if i not in M500]


def rows(tag, kind):
    p = next((d / f"{tag}.{kind}.jsonl" for d in (a.new, a.old) if (d / f"{tag}.{kind}.jsonl").exists()), None)
    return p and [json.loads(l) for l in p.read_text().splitlines()]


seeds = [s for s in range(3) if rows(a.r2.format(s), "mathtest") and rows(a.r1.format(s), "mathtest")]
arms = {"untrained": ["c2_base", "c2_base_b", "r2_untrained"], "round 1": [a.r1.format(s) for s in seeds],
        "round 1 (job 170)": [f"p10_pair_s{s}_b" for s in seeds], "round 2": [a.r2.format(s) for s in seeds],
        "untrained + step-by-step prompt": ["prompt_next"], "line only": [f"opsd2_lineonly_s{s}" for s in range(3)]}
print("seeds", seeds)
for kind in ("mathtest", "quiz", "quiz_greedy"):
    R = {k: [r for r in (rows(t, kind) for t in v) if r] for k, v in arms.items()}
    R = {k: v for k, v in R.items() if v}
    if kind == "mathtest":
        R = {k: [[r[i] for i in keep] for r in v] for k, v in R.items()}
    X = {k: np.array([[np.mean(x["correct"]) for x in r] for r in v]) for k, v in R.items()}
    print(f"\n== {kind}, n={X['untrained'].shape[1]}")
    for k, v in R.items():
        text = [x["text"] if "text" in x else x["texts"][0] for r in v for x in r]
        print(f"{k:32} {100 * X[k].mean():.1f} {[round(100 * float(m), 1) for m in X[k].mean(1)]} no answer "
              f"{100 * np.mean([np.mean([y is None for y in x['answers']]) for r in v for x in r]):.1f}% median chars {np.median([len(t) for t in text]):.0f}")
    r1, r2, u = X["round 1"], X["round 2"], X["untrained"]
    print("DECIDES  round 2 - round 1:" if kind == "mathtest" else "round 2 - round 1:", fmt(r2, r1, True),
          "per seed", [round(100 * float(d), 1) for d in (r2 - r1).mean(1)])
    print("round 2 - untrained:", fmt(r2, u, False), "| round 1 - untrained:", fmt(r1, u, False))
    if kind == "mathtest":
        ans = np.array([all(r[i]["pred"] is not None for r in R["untrained"][:2]) for i in range(len(keep))])
        for name, m in (("untrained answers", ans), ("untrained does not", ~ans)):
            print(f"  {name} ({m.sum()}): round 2 - round 1 {fmt(r2[:, m], r1[:, m], True)} | round 2 - untrained {fmt(r2[:, m], u[:, m], False)}")
for s in seeds:
    for d in (a.new, a.old):
        p = d.parent / "results" / f"{a.r2.format(s)}.json"
        if p.exists():
            t = json.loads(p.read_text())["train"]
            print(f"seed {s}: held-out pairs {t['held_out']} loss {t['loss_first']} -> {t['loss_last']}, {t['steps']} steps")
            break
