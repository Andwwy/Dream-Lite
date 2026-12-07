"""Split each run's MATH-500 change vs B0 into: problems where B0 gave no answer (runaway / no box) vs the rest.

  python overnight/analysis/gain_split.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
L = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
b0 = L(R / "baselines/outputs/b0.math500.jsonl")
nop = [i for i, r in enumerate(b0) if r["pred"] is None]
has = [i for i, r in enumerate(b0) if r["pred"] is not None]
print(f"B0: {len(nop)} problems with no extracted answer (0 right), {len(has)} with one ({sum(b0[i]['correct'] for i in has)} right)")
runs = {"dream_devstop": "fixes/outputs/dream_devstop", "dream_full": "dream/outputs/dream_s0_n1",
        "dream_replay": "fixes/outputs/dreamr_s0", **{f"b3ds_s{s}": f"fixes/outputs/b3ds_s{s}" for s in range(3)},
        **{f"b3_s{s}": f"baselines/outputs/b3_s{s}" for s in range(3)}, **{f"b2_s{s}": f"baselines/outputs/b2_s{s}" for s in range(3)}}
for name, rel in runs.items():
    p = R / f"{rel}.math500.jsonl"
    if not p.exists():
        continue
    X = L(p)
    a = sum(X[i]["correct"] for i in nop)
    b = sum(X[i]["correct"] for i in has) - sum(b0[i]["correct"] for i in has)
    print(f"{name:14s} acc {100 * sum(r['correct'] for r in X) / len(X):.1f} | gain on B0-no-answer {a:+d} | on the rest {b:+d}"
          f" | no answer now {sum(r['pred'] is None for r in X)}")
