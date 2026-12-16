"""Winner/loser pair runs: quiz scores per arm, and what training did to held-out winners and losers.

  python overnight/pairs_stats.py [pairs|steady]      job 110 (default) | job 120
"""
import json
import statistics as st
import sys
from pathlib import Path

P = sys.argv[1] if len(sys.argv) > 1 else "pairs"
O = Path(__file__).resolve().parent.parent / "results/overnight_pod"
R = lambda t: json.loads((O / "results" / f"{t}.json").read_text())
sd = lambda v: st.stdev(v) if len(v) > 1 else float("nan")


def outcomes(tag, name):
    """Per problem: share of tries that were right, share that gave no answer, and the majority vote's correctness."""
    L = [json.loads(l) for l in (O / "outputs" / f"{tag}.{name}.jsonl").read_text().splitlines()]
    return [sum(x["correct"]) / len(x["correct"]) for x in L], [sum(a is None for a in x["answers"]) / len(x["answers"]) for x in L]


b3, b3n = outcomes("pairs_base", "quiz")
b1, b1n = outcomes("pairs_base", "quiz_greedy")
print(f"base: quiz {100 * st.mean(b3):.1f} (no answer {100 * st.mean(b3n):.1f}%), greedy {100 * st.mean(b1):.1f} (no answer {100 * st.mean(b1n):.1f}%)")
for c, label in (("b", "all pairs"), ("a", "~640 pairs")):
    if not list((O / "results").glob(f"{P}_*_{c}.json")):
        continue
    print(f"\n== {label}")
    quiz = {}
    for arm in ("win", "pair", "rand"):
        seeds = [s for s in range(3) if (O / "outputs" / f"{P}_{arm}_s{s}_{c}.quiz.jsonl").exists()]
        if seeds:
            T = [f"{P}_{arm}_s{s}_{c}" for s in seeds]
            q, g = [outcomes(t, "quiz") for t in T], [outcomes(t, "quiz_greedy") for t in T]
            quiz[arm] = {s: 100 * st.mean(x[0]) for s, x in zip(seeds, q)}
            v, w = list(quiz[arm].values()), [100 * st.mean(x[0]) for x in g]
            print(f"{arm:5} quiz {st.mean(v):.1f} ± {sd(v):.1f} {[round(x, 1) for x in v]} no answer {100 * st.mean(st.mean(x[1]) for x in q):.1f}% | "
                  f"greedy {st.mean(w):.1f} ± {sd(w):.1f} {[round(x, 1) for x in w]} no answer {100 * st.mean(st.mean(x[1]) for x in g):.1f}%")
        H = [R(f"{P}_{arm}_s{s}_{c}")["train"]["held_out"] for s in range(3) if (O / "results" / f"{P}_{arm}_s{s}_{c}.json").exists()]
        if H:
            print("      held-out: " + ", ".join(f"{k} {st.mean(h[k] for h in H):.3f}" for k in H[0]))
    for other in ("win", "rand"):
        both = sorted(set(quiz.get("pair", {})) & set(quiz.get(other, {})))
        if both:
            d = [quiz["pair"][s] - quiz[other][s] for s in both]
            print(f"pair - {other}: {st.mean(d):+.1f}, per seed {[round(x, 1) for x in d]}")
