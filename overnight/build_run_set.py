"""Finishing-targeted training set: dreamed problems where the base model's greedy solution gave no
answer, paired with its own sampled solutions that did finish. Votes are ignored (as in the
format-only control), so no agreement filter and no gold answers.

  python overnight/build_run_set.py results/overnight_pod/nights/big.greedy.jsonl results/overnight_pod/nights/big.run.raw.jsonl
  python -m dreamlite.curate results/overnight_pod/nights/big.run.raw.jsonl results/overnight_pod/nights/big.run.jsonl --first_match --per_problem 2   (as run; --first_match is gone since the audit, curate now drops texts whose boxes disagree)
"""
import json
import random
import sys
from collections import Counter

src, out = sys.argv[1:3]
rng = random.Random(0)
rows = [json.loads(l) for l in open(src) if l.strip()]
run = [r for r in rows if r["greedy_answer"] is None]
kept, nq, n_ans = [], 0, Counter()
for r in run:
    idx = [i for i, x in enumerate(r["answers"]) if x is not None]
    n_ans[len(idx)] += 1
    rng.shuffle(idx)
    seen = set()
    for i in idx:
        t = r["texts"][i]
        if t in seen:
            continue
        seen.add(t)
        kept.append(dict(problem=r["problem"], solution=t))
        if len(seen) == 2:
            break
    nq += bool(seen)
open(out, "w").write("\n".join(json.dumps(x) for x in kept) + "\n")
print(json.dumps(dict(problems=len(rows), greedy_no_answer=len(run), kept_questions=nq, kept_pairs=len(kept),
                      answered_samples_per_problem=dict(sorted(n_ans.items())),
                      median_solution_chars=sorted(len(x["solution"]) for x in kept)[len(kept) // 2])))
