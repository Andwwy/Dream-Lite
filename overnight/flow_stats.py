"""Gross flows behind the net gain: what happens to each base-model outcome after the 100k recipe,
how much of that is seed noise, and how many problems move the same way in every seed.

  python overnight/flow_stats.py

Reads per-example outputs in results/overnight_pod/outputs/ (git-ignored; synced from the pod).
"""
import itertools
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results/overnight_pod"
L = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
ARMS = {"recipe": [f"big57_100k_s{s}" for s in range(8)], "control": [f"bigany_100k_s{s}" for s in range(8)]}
state = lambda r: "right" if r["correct"] else ("noans" if r["pred"] is None else "wrong")
S = ("right", "wrong", "noans")

for s in ("mathtest", "gsm8k"):
    b0 = [state(r) for r in L(R / f"outputs/b0_pod.{s}.jsonl")]
    n = len(b0)
    print(f"\n=== {s} (n={n}) ===")
    for arm, tags in ARMS.items():
        runs = [[state(r) for r in L(R / f"outputs/{t}.{s}.jsonl")] for t in tags]
        print(f"{arm}: base outcome -> outcome after training (mean problems over 8 seeds)")
        for a in S:
            idx = [i for i in range(n) if b0[i] == a]
            if not idx:
                continue
            row = {b: st.mean(sum(X[i] == b for i in idx) for X in runs) for b in S}
            print(f"   base {a:5s} ({len(idx):4d}): " + " | ".join(f"{b} {row[b]:6.1f}" for b in S))
        # correctness changed vs base, and between two seeds of the same recipe
        vs_base = st.mean(sum((b0[i] == "right") != (X[i] == "right") for i in range(n)) for X in runs)
        pair = st.mean(sum((X[i] == "right") != (Y[i] == "right") for i in range(n))
                       for X, Y in itertools.combinations(runs, 2))
        print(f"   correctness differs from base on {vs_base:.0f} problems ({100 * vs_base / n:.1f}%); "
              f"between two seeds of this arm on {pair:.0f} ({100 * pair / n:.1f}%)")
        # problems that move the same way in (almost) every seed
        k = [sum(X[i] == "right" for X in runs) for i in range(n)]
        for a in S:
            idx = [i for i in range(n) if b0[i] == a]
            if not idx:
                continue
            print(f"   base {a:5s}: right in 8/8 seeds {sum(k[i] == 8 for i in idx):4d} | 7+ {sum(k[i] >= 7 for i in idx):4d} | "
                  f"1 or 0 {sum(k[i] <= 1 for i in idx):4d} | 0/8 {sum(k[i] == 0 for i in idx):4d}")
        if s == "mathtest":
            nk = [sum(X[i] == "noans" for X in runs) for i in range(n)]
            print(f"   no answer in 8/8 seeds: {sum(x == 8 for x in nk)} | in 1-7 seeds: {sum(0 < x < 8 for x in nk)} | never: {sum(x == 0 for x in nk)}")
