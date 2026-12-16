"""How much a vote knows that one greedy answer does not, for the untrained model, from saved outputs (no GPU).

MATH-500 and GSM8K test: greedy and 8 samples (B0, B1). Quiz (500 problems held out of MATH train): greedy and 3 samples.
"vote of m" averages over disjoint groups of m samples, so the three sets can be compared at m = 3.
"""
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

from dreamlite.answers import equiv, vote

R = Path(__file__).resolve().parent.parent / "results"
B = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "baselines/outputs"
load = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def right(answers, gold, num):
    if num:
        seen = Counter(x for x in answers if x is not None)
        return bool(seen) and abs(seen.most_common(1)[0][0] - gold) < 1e-4
    return equiv(vote(answers)[0], gold)


def report(name, greedy, samples, gold, num):
    """greedy: list of (pred, correct); samples: list of answer lists."""
    n, k = len(gold), len(samples[0])
    g = [c for _, c in greedy]
    row = f"{name:9} n={n} greedy {100 * st.mean(g):.1f} (no answer {100 * st.mean(p is None for p, _ in greedy):.1f}%)"
    for m in (1, 3, 8):
        if m <= k:
            v = [[right(a[i:i + m], y, num) for i in range(0, k - m + 1, m)] for a, y in zip(samples, gold)]
            row += f" | vote of {m}: {100 * st.mean(st.mean(x) for x in v):.1f}"
    print(row)
    v = [right(a, y, num) for a, y in zip(samples, gold)]
    has = [p is not None for p, _ in greedy]
    for lab, keep in (("greedy answered", has), ("greedy gave none", [not h for h in has])):
        ix = [i for i in range(n) if keep[i]]
        if ix:
            print(f"          {lab}: {len(ix)} problems, greedy right {sum(g[i] for i in ix)}, vote of {k} right {sum(v[i] for i in ix)}")
    rng, d = random.Random(0), [x - y for x, y in zip(v, g)]
    bs = sorted(100 * st.mean(rng.choices(d, k=n)) for _ in range(2000))
    print(f"          vote of {k} - greedy: {100 * st.mean(d):+.1f} [{bs[50]:+.1f}, {bs[1949]:+.1f}]")


if __name__ == "__main__":
    for name, num in (("math500", False), ("gsm8k", True)):
        b0, b1 = load(B / f"b0.{name}.jsonl"), load(B / f"b1.{name}.jsonl")
        report(name, [(x["pred"], x["correct"]) for x in b0], [x["answers"] for x in b1], [x["gold"] for x in b1], num)
    O = R / "overnight_pod/outputs"
    q, g = load(O / "pairs_base.quiz.jsonl"), load(O / "pairs_base.quiz_greedy.jsonl")
    report("quiz", [(x["answers"][0], x["correct"][0]) for x in g], [x["answers"] for x in q], [x["gold"] for x in q], False)
