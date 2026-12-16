"""Training sets from dreamed problems where the vote and the model's greedy answer disagree. No gold answers.

  python -m dreamlite.teachable GREEDY.jsonl OUT_PREFIX [--min_votes 4] [--held 100]

A problem is teachable when at least --min_votes of 8 samples agree and the greedy answer is missing or different.
Every set covers the same problems in the same order:
  OUT.voted.jsonl     {problem, solution}: a random solution with the voted answer      (OPSD reference)
  OUT.random.jsonl    the same, but a random finished solution, votes ignored           (control: is voting needed?)
  OUT.outvoted.jsonl  the same, but a random finished solution with another answer      (control: is the content used?)
  OUT.train.jsonl, OUT.held.jsonl   winner = the voted solution above, loser = the greedy solution (dreamlite.pairs)
The held-out problems appear only in OUT.held.jsonl. Texts are cut after the answer, as in dreamlite.pairs. A greedy
solution that ran into the token limit is marked loser_cut: it never ended, so training must not add an end token.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .answers import equiv, extract_math, normalize
from .curate import trim
from .infer import BASE
from .pairs import digits


def same(a, b):
    """The same answer, also when only notation, units or letters differ."""
    return equiv(a, b) or bool(digits(a) and digits(a) == digits(b))


def broken(a):
    return "\\boxed" in a or len(a) > 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("out")
    ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--held", type=int, default=100)
    ap.add_argument("--max_tokens", type=int, default=1024, help="the token limit the greedy solutions were made with")
    ap.add_argument("--tokenizer", default=BASE)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rng = random.Random(0)
    n, out, seen = Counter(), [], set()
    for r in map(json.loads, Path(a.greedy).read_text().splitlines()):
        n["problems"] += 1
        maj, g = r["majority"], r["greedy_answer"]
        if maj is None or r["agree"] < a.min_votes or (g is not None and equiv(g, maj)):
            continue
        n["teachable"] += 1
        if broken(maj) or (g is not None and (broken(g) or same(g, maj))):
            n["dropped_answer_unclear"] += 1
            continue
        lo = sum(x is not None and g is not None and equiv(x, g) for x in r["answers"])
        if lo >= r["agree"]:
            n["dropped_tie"] += 1
            continue
        if r["problem"] in seen:
            n["dropped_duplicate"] += 1
            continue

        def pick(idx):
            """A random usable solution among idx, cut after its answer: (text, its answer)."""
            idx = sorted(idx)
            rng.shuffle(idx)
            for i in idx:
                t = trim(r["texts"][i], first_match=True)
                if t and equiv(normalize(extract_math(t)), r["answers"][i]):
                    return t, r["answers"][i]
            return None, None
        done = [i for i, x in enumerate(r["answers"]) if x is not None and not broken(x)]
        voted, _ = pick(r["majority_idx"])
        rand, ra = pick(done)
        other, _ = pick([i for i in done if i not in set(r["majority_idx"]) and not same(r["answers"][i], maj)])
        if voted is None or other is None:
            n["dropped_no_usable_solution"] += 1
            continue
        loser, cut = r["greedy"], False
        if g is None:
            cut = len(tok(loser)["input_ids"]) >= a.max_tokens - 2
            n["greedy_cut_off" if cut else "greedy_stopped_without_answer"] += 1
        else:
            loser = trim(loser, first_match=True) or loser
            n["greedy_differs"] += 1
        n["random_has_voted_answer"] += equiv(ra, maj)
        seen.add(r["problem"])
        out.append(dict(problem=r["problem"], voted=voted, random=rand, outvoted=other, loser=loser, loser_cut=cut,
                        votes_w=r["agree"], votes_l=lo, weight=(r["agree"] - lo) / len(r["answers"])))
    rng.shuffle(out)
    held, train = out[:a.held], out[a.held:]
    write = lambda name, rows: Path(f"{a.out}.{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    for k in ("voted", "random", "outvoted"):
        write(k, [dict(problem=x["problem"], solution=x[k]) for x in train])
    pair = lambda x: dict(problem=x["problem"], winner=x["voted"], **{k: x[k] for k in ("loser", "loser_cut", "votes_w", "votes_l", "weight")})
    write("train", map(pair, train))
    write("held", map(pair, held))
    print(json.dumps(dict(**n, kept=len(out), train=len(train), held=len(held), votes=dict(sorted(Counter(x["votes_w"] for x in out).items())))))


if __name__ == "__main__":
    main()
