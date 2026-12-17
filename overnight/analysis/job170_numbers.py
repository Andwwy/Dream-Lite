"""Job 170's side numbers: held-out pairs, and where the MATH 4,500 gap comes from. Run from the repo root with overnight/ on PYTHONPATH."""
import json
from pathlib import Path

import numpy as np

from consolidate_stats import M500, interval

O, R = Path("results/overnight_pod/outputs"), Path("results/overnight_pod/results")
keep = [i for i in range(5000) if i not in M500]
T = {"base": ["c2_base", "c2_base_b"]} | {a: [f"p10_{a}_s{s}_b" for s in range(3)] for a in ("pair", "win")}
D = {a: [[json.loads(l) for l in open(O / f"{t}.mathtest.jsonl")] for t in v] for a, v in T.items()}
X = {a: np.array([[float(np.mean(r[i]["correct"])) for i in keep] for r in d]) for a, d in D.items()}
A = {a: np.array([[r[i]["pred"] is not None for i in keep] for r in d]) for a, d in D.items()}
b = A["base"].all(0)
lev = np.array([D["base"][0][i]["level"] for i in keep])
f = lambda a, c, p: "%+.2f [%+.2f, %+.2f]" % interval(a, c, p)
print("untrained answered", b.sum(), "of", len(b))
for a in X:
    print(f"{a:5s} all {100*X[a].mean():.1f} | untrained answered {100*X[a][:, b].mean():.1f} | untrained did not {100*X[a][:, ~b].mean():.1f} "
          f"| right among own answers {100*X[a].sum()/A[a].sum():.1f}", {l[-1]: round(100*X[a][:, lev == l].mean(), 1) for l in sorted(set(lev))})
    if a != "base":
        print("   gap where untrained answered", f(X[a][:, b], X["base"][:, b], False), "| where not", f(X[a][:, ~b], X["base"][:, ~b], False),
              "| points of the total:", np.round(100*(X[a].mean(0)-X["base"].mean(0))[b].sum()/len(b), 2), np.round(100*(X[a].mean(0)-X["base"].mean(0))[~b].sum()/len(b), 2))
for a in ("pair", "win"):
    for s in range(3):
        j = json.loads((R / f"p10_{a}_s{s}_b.json").read_text()); t = j["train"]
        print(a, s, t["held_out"], "loss", t["loss_first"], t["loss_last"], "steps", t["steps"], "quiz by try", j["quiz"]["by_try"], "sec", t["seconds"])
for s in ("c2_base", "c2_base_b"):
    print(s, json.loads((R / f"{s}.json").read_text()).get("quiz"))
