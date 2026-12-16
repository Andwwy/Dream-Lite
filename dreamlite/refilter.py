"""Re-filter saved rehearsal samples (rehearse.py --save_samples) without new generation.

  python -m dreamlite.refilter runs/nights/x.samples.jsonl out.kept.jsonl --lo 5 --hi 7 --per_problem 2

A problem is kept when its majority group has lo..hi of the k votes; up to per_problem of the
majority solutions are kept (distinct texts, in sample order). Uses only the model's own votes,
never gold answers. --per_problem 0 keeps every majority solution. A JSON summary goes to stdout.

Format-only control: --any_sample ignores the votes and keeps per_problem random samples that
contain an extractable answer, on --max_problems random problems in the lo..hi band.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--lo", type=int, default=5)
    ap.add_argument("--hi", type=int, default=7)
    ap.add_argument("--per_problem", type=int, default=2)
    ap.add_argument("--any_sample", action="store_true")
    ap.add_argument("--max_problems", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", default="first", choices=["first", "longest"],
                    help="which majority solutions to keep: in sample order, or the longest first")
    ap.add_argument("--agree_with", help="another vote record (jsonl of problem, majority, agree): keep only "
                    "problems whose majority there has >= --agree_min votes and the same answer")
    ap.add_argument("--agree_min", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in Path(a.samples).read_text().splitlines() if l]
    rows = [r for r in rows if a.lo <= r["agree"] <= a.hi and r["majority"] is not None]
    if a.agree_with:
        from .answers import equiv
        other = {}
        for l in Path(a.agree_with).read_text().splitlines():
            if l:
                o = json.loads(l)
                other[o["problem"]] = o
        rows = [r for r in rows if r["problem"] in other and other[r["problem"]]["agree"] >= a.agree_min
                and other[r["problem"]]["majority"] is not None and equiv(other[r["problem"]]["majority"], r["majority"])]
    if a.max_problems and len(rows) > a.max_problems:
        rows = rng.sample(rows, a.max_problems)
    kept, nq, hist = [], 0, Counter()
    for r in rows:
        idx = r["majority_idx"]
        if a.pick == "longest":
            idx = sorted(idx, key=lambda i: -len(r["texts"][i]))
        if a.any_sample:
            idx = [i for i, x in enumerate(r["answers"]) if x is not None]
            rng.shuffle(idx)
        nq += 1
        seen, got = set(), 0
        for i in idx:
            t = r["texts"][i]
            if t in seen:
                continue
            seen.add(t)
            kept.append(dict(problem=r["problem"], solution=t))
            got += 1
            if a.per_problem and got >= a.per_problem:
                break
        hist[r["agree"]] += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(x) for x in kept) + "\n")
    print(json.dumps(dict(any_sample=a.any_sample, in_band=len(rows), kept_questions=nq, kept_pairs=len(kept), lo=a.lo, hi=a.hi,
                          per_problem=a.per_problem, pick=a.pick, mean_chars=round(sum(len(x['solution']) for x in kept) / max(1, len(kept))), by_agree=dict(sorted(hist.items())))), flush=True)


if __name__ == "__main__":
    main()
