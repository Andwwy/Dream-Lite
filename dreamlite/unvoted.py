"""OPSD references with no voting anywhere: random dreamed problems, each with one random finished attempt. No gold answers.

  python -m dreamlite.unvoted SAMPLES.jsonl OUT.jsonl [--n 325] [--seed 0]

A problem is kept whatever its votes; it is skipped only if none of its 8 attempts has a usable boxed answer, or if it
shares a 13-word run with the quiz or the MATH test set (the same check as for the voted sets).
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from . import data
from .answers import equiv, extract_math, normalize
from .curate import trim
from .imagine import ngrams
from .teachable import broken

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=325)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in Path(a.samples).read_text().splitlines() if l]
    rng.shuffle(rows)
    test = set()
    for r in data.math_train_dev()[1] + data.math_test():
        test |= ngrams(r["problem"])
    out, n, seen = [], Counter(), set()
    for r in rows:
        if len(out) == a.n:
            break
        if r["problem"] in seen or ngrams(r["problem"]) & test:
            n["skipped_duplicate_or_overlap"] += 1
            continue
        order = [i for i, x in enumerate(r["answers"]) if x is not None and not broken(x)]
        rng.shuffle(order)
        for i in order:
            t = trim(r["texts"][i], first_match=True)
            if t and equiv(normalize(extract_math(t)), r["answers"][i]):
                seen.add(r["problem"])
                out.append(dict(problem=r["problem"], solution=t))
                n["votes_for_problem_" + str(r["agree"])] += 1
                n["reference_has_top_answer"] += i in r["majority_idx"]
                break
        else:
            n["skipped_no_usable_attempt"] += 1
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(json.dumps(dict(kept=len(out), **dict(sorted(n.items())))))
