"""Re-filter saved rehearsal samples (rehearse.py --save_samples) without new generation.

  python -m dreamlite.refilter runs/nights/x.samples.jsonl out.kept.jsonl --lo 5 --hi 7 --per_problem 2 [--control ctl.jsonl]

A problem is kept when its majority group has lo..hi of the k votes; up to per_problem of the
majority solutions are kept (distinct texts, in sample order). Uses only the model's own votes,
never gold answers. --per_problem 0 keeps every majority solution. A JSON summary goes to stdout.
Only finished attempts whose boxes all agree are used (curate.answer_text), so that curate drops none
of them and both files keep the same problems.

Vote-ignored control: --control writes the SAME problems, each with as many random finished attempts
(any answer) as the voted file has for it, so that the two differ only in whether the vote chose.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .curate import answer_text


def take(r, idx, n):
    """Up to n (0: all) attempts of r among idx, in that order, that are finished, unambiguous and distinct once cut."""
    seen, got = set(), []
    for i in idx:
        t = answer_text(r["texts"][i]) if r["finish"][i] == "stop" and r["answers"][i] is not None else None
        if t is None or t in seen:
            continue
        seen.add(t)
        got.append(r["texts"][i])
        if n and len(got) >= n:
            break
    return got


def write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(x) + "\n" for x in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--lo", type=int, default=5)
    ap.add_argument("--hi", type=int, default=7)
    ap.add_argument("--per_problem", type=int, default=2)
    ap.add_argument("--control", help="also write the vote-ignored control on the same problems here")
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
    kept, ctl, hist = [], [], Counter()
    for r in rows:
        idx = r["majority_idx"]
        if a.pick == "longest":
            idx = sorted(idx, key=lambda i: -len(r["texts"][i]))
        got = take(r, idx, a.per_problem)
        if not got:
            continue
        kept += [dict(problem=r["problem"], solution=t) for t in got]
        if a.control:
            idx = list(range(len(r["texts"])))
            rng.shuffle(idx)
            ctl += [dict(problem=r["problem"], solution=t) for t in take(r, idx, len(got))]
        hist[r["agree"]] += 1
    write(a.out, kept)
    if a.control:
        write(a.control, ctl)
    mean = lambda L: round(sum(len(x["solution"]) for x in L) / max(1, len(L)))
    print(json.dumps(dict(in_band=len(rows), kept_questions=sum(hist.values()), kept_pairs=len(kept), control_pairs=len(ctl),
                          lo=a.lo, hi=a.hi, per_problem=a.per_problem, pick=a.pick, mean_chars=mean(kept),
                          control_mean_chars=mean(ctl), by_agree=dict(sorted(hist.items())))), flush=True)


if __name__ == "__main__":
    main()
