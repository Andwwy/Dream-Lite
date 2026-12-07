"""Task B: fixed samples for hand judgement (seed 0).

  python overnight/analysis/sample.py kept|unan|low [start] [end]
"""
import json
import random
import sys
from pathlib import Path

N = Path(__file__).resolve().parents[2] / "results/dream/nights"
A = [json.loads(l) for l in (N / "dream_s0_n1.all.jsonl").read_text().splitlines() if l.strip()]
pools = {"kept": [r for r in A if r["kept"]], "unan": [r for r in A if r["agree"] == 8],
         "low": [r for r in A if r["agree"] in (3, 4)]}
size = {"kept": 60, "unan": 30, "low": 30}
which = sys.argv[1]
S = random.Random(0).sample(pools[which], size[which])
lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(S))
for i, r in enumerate(S[lo:hi], lo):
    print(f"#{i} agree={r['agree']} majority={r['majority']!r}\n{r['problem']}\n")
