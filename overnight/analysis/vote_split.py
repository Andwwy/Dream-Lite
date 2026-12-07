"""How much of the vote-of-8 gain (B1 vs B0) is on problems B0 already answers?

  python overnight/analysis/vote_split.py

This is the reasoning headroom dreaming could transfer into the greedy model.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results/baselines/outputs"
L = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
for s in ("math500", "gsm8k"):
    b0, b1 = L(R / f"b0.{s}.jsonl"), L(R / f"b1.{s}.jsonl")
    nop = [i for i, r in enumerate(b0) if r["pred"] is None]
    has = [i for i, r in enumerate(b0) if r["pred"] is not None]
    g = lambda X, idx: sum(bool(X[i]["correct"]) for i in idx)
    print(f"{s}: n {len(b0)} | B0 no answer {len(nop)} | B0 right on answered {g(b0, has)} of {len(has)}")
    print(f"   vote@8 right on B0-no-answer: {g(b1, nop)} | on answered: {g(b1, has)} ({g(b1, has) - g(b0, has):+d})")
    w2r = sum(1 for i in has if not b0[i]["correct"] and b1[i]["correct"])
    r2w = sum(1 for i in has if b0[i]["correct"] and not b1[i]["correct"])
    print(f"   answered: greedy wrong -> vote right {w2r} | greedy right -> vote wrong {r2w}")
