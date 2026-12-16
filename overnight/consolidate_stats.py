"""Job 130: does OPSD on voted dreams beat base and the outvoted control? Rule in POD_LOG.md, 2026-12-16.

Decided on the 4,500 MATH test problems outside MATH-500. Written while the job ran, before any score was seen.
  python overnight/consolidate_stats.py [OUTPUT_DIR]
"""
import json
import random
import statistics as st
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
O = Path(sys.argv[1]) if len(sys.argv) > 1 else H.parent / "results/overnight_pod/outputs"
M500 = set(json.loads((H / "math500_in_mathtest.json").read_text()))
ARMS = {"voted": "opsd_voted_s{}", "outvoted": "opsd_outvoted_s{}", "pairs": "t_pair_s{}_b"}
read = lambda t, n: [json.loads(l) for l in (O / f"{t}.{n}.jsonl").read_text().splitlines()]
mean = lambda v: 100 * sum(v) / len(v)
sd = lambda v: st.stdev(v) if len(v) > 1 else float("nan")
SETS = {"MATH 4,500 (decides)": lambda i: i not in M500, "MATH-500": lambda i: i in M500}

B = read("c_base", "mathtest")
X = {a: {s: read(f.format(s), "mathtest") for s in range(3) if (O / f"{f.format(s)}.mathtest.jsonl").exists()} for a, f in ARMS.items()}


def ci(d, n=4000):
    """95% interval over problems of the mean of per-problem differences."""
    rng = random.Random(0)
    v = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return f"[{v[int(.025 * n)]:+.1f}, {v[int(.975 * n)]:+.1f}]"


def diff(a, b, ix, seeds=None):
    """Per-problem seed-averaged correctness of a minus b; b = None is the untrained model."""
    s = seeds or sorted(X[a])
    return [st.mean(X[a][k][i]["correct"] for k in s) - (B[i]["correct"] if b is None else st.mean(X[b][k][i]["correct"] for k in s)) for i in ix]


for name, keep in SETS.items():
    ix = [i for i in range(len(B)) if keep(i)]
    print(f"\n== {name}, n={len(ix)}\nbase      {mean([B[i]['correct'] for i in ix]):.1f}  no answer {mean([B[i]['pred'] is None for i in ix]):.1f}%")
    for a in X:
        if not X[a]:
            continue
        acc = [mean([r[i]["correct"] for i in ix]) for r in X[a].values()]
        d = diff(a, None, ix)
        un = [i for i in ix if B[i]["pred"] is None]
        part = 100 * sum(diff(a, None, un)) / len(ix)
        print(f"{a:9} {st.mean(acc):.1f} ± {sd(acc):.1f} {[round(v, 1) for v in acc]}  no answer "
              f"{st.mean(mean([r[i]['pred'] is None for i in ix]) for r in X[a].values()):.1f}%  vs base {mean(d):+.1f} {ci(d)}"
              f"  (from problems base left unanswered {part:+.1f}, from the rest {mean(d) - part:+.1f})")
    for a, b in (("voted", "outvoted"), ("voted", "pairs")):
        s = sorted(set(X[a]) & set(X[b]))
        if s:
            d = diff(a, b, ix, s)
            print(f"{a} - {b}: {mean(d):+.1f} {ci(d)}, per seed {[round(mean(diff(a, b, ix, [k])), 1) for k in s]}")

ix = [i for i in range(len(B)) if i not in M500]
s = sorted(set(X["voted"]) & set(X["outvoted"]))
if len(s) == 3:
    vb, vo, per = mean(diff("voted", None, ix)), mean(diff("voted", "outvoted", ix)), [mean(diff("voted", "outvoted", ix, [k])) for k in s]
    print(f"\nRULE: beats base by 2+: {vb >= 2} ({vb:+.1f}) | beats outvoted by 2+: {vo >= 2} ({vo:+.1f}) | in every seed: {min(per) > 0} "
          f"-> {'PASS' if vb >= 2 and vo >= 2 and min(per) > 0 else 'FAIL'}")

print("\n== quiz (500): 3 tries averaged | greedy | no answer")
for a, f in [("base", "c_base"), *ARMS.items()]:
    tags = [t for t in ([f] if a == "base" else [f.format(k) for k in range(3)]) if (O / f"{t}.quiz.jsonl").exists()]
    if tags:
        q = [mean([st.mean(x["correct"]) for x in read(t, "quiz")]) for t in tags]
        g = [mean([st.mean(x["correct"]) for x in read(t, "quiz_greedy")]) for t in tags]
        n = [mean([x["answers"][0] is None for x in read(t, "quiz_greedy")]) for t in tags]
        print(f"{a:9} {st.mean(q):.1f} {[round(v, 1) for v in q]} | {st.mean(g):.1f} {[round(v, 1) for v in g]} | {st.mean(n):.1f}%")
