"""Training sets from dreamed problems where the vote and the model's greedy answer disagree. No gold answers.

  python -m dreamlite.teachable GREEDY.jsonl OUT_PREFIX [--train 325]

A problem is teachable when 5 to 7 of its 8 samples agree and the greedy answer is missing or different.
Every OPSD set covers the same problems in the same order:
  OUT.voted.jsonl     {problem, solution}: a solution with the voted answer                  (OPSD reference)
  OUT.outvoted.jsonl  the same, but a solution with another answer                           (control: does the answer matter?)
  OUT.other.jsonl     {problem, shown_problem, solution}: the voted solution of another problem in the set, with
                      that problem; each used once, never with a near-copy or the same answer  (control: is the content used?)
  OUT.train.jsonl, OUT.held.jsonl   winner = the voted solution above, loser = the greedy solution (dreamlite.pairs)
The first --train problems (random order, seed 0) are the OPSD sets and OUT.train; the rest appear only in OUT.held.
A reference must be finished and give one answer: every box in it agrees (curate.answer_text), and it ends at the
sentence holding its first box. Of the usable voted and outvoted solutions of a problem, the pair closest in length
(characters) is taken, so that the arms differ in the answer, not in length. A greedy solution that ran into the token
limit is marked loser_cut: it never ended, so training must not add an end token.
"""
import argparse
import json
import random
import statistics as st
from collections import Counter
from pathlib import Path

from .answers import equiv
from .curate import answer_text
from .imagine import ngrams
from .pairs import digits

LO, HI = 5, 7          # votes of 8 for the voted answer: the rule fixed in the proposal


def same(a, b):
    """The same answer, also when only notation, units or letters differ, or one is a chain ("\\frac{3}{6}=\\frac{1}{2}")."""
    last = lambda x: x.split("=")[-1]
    return equiv(a, b) or equiv(last(a), last(b)) or bool(digits(a) and digits(a) == digits(b))


def broken(a):
    return "\\boxed" in a or len(a) > 25


def usable(r, i):
    """Attempt i of record r as a reference (cut after its answer), or None if it is unfinished or ambiguous."""
    if r["finish"][i] != "stop" or r["answers"][i] is None or broken(r["answers"][i]):
        return None
    return answer_text(r["texts"][i])


def near(p, q):
    """Two problems that share an 8-word run: too alike to show one as the other's unrelated example."""
    return bool(ngrams(p, 8) & ngrams(q, 8))


def derange(rows, rng):
    """perm: each index once, never perm[i] == i, never a problem shown with a near-copy or one with the same answer."""
    bad = lambda i, j: i == j or same(rows[i]["answer"], rows[j]["answer"]) or near(rows[i]["problem"], rows[j]["problem"])
    perm = list(range(len(rows)))
    rng.shuffle(perm)
    for i in range(len(rows)):
        if bad(i, perm[i]):        # swap with a j for which both new pairs are fine (earlier ones stay fine)
            js = list(range(len(rows)))
            rng.shuffle(js)
            j = next(j for j in js if not bad(i, perm[j]) and not bad(j, perm[i]))
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=325, help="problems in the OPSD sets and OUT.train; the rest are held")
    a = ap.parse_args()
    rng = random.Random(0)
    n, out, seen = Counter(), [], set()
    for r in map(json.loads, Path(a.greedy).read_text().splitlines()):
        n["problems"] += 1
        maj, g = r["majority"], r["greedy_answer"]
        if maj is None or not LO <= r["agree"] <= HI or (g is not None and equiv(g, maj)):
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
        win = set(r["majority_idx"])
        refs = [usable(r, i) for i in range(len(r["texts"]))]
        vs = [t for i, t in enumerate(refs) if t and i in win]
        outs = [t for i, t in enumerate(refs) if t and i not in win and not same(r["answers"][i], maj)]
        if not vs or not outs:
            n["dropped_no_usable_voted" if not vs else "dropped_no_usable_outvoted"] += 1
            continue
        # closest in length; ties go to the earlier attempts (a fixed rule, nothing tuned)
        voted, other = min(((v, o) for v in vs for o in outs), key=lambda p: abs(len(p[0]) - len(p[1])))
        if r["greedy_finish"] == "length":
            loser, cut = r["greedy"], True
            n["greedy_cut_off"] += 1
        elif g is None:
            loser, cut = r["greedy"], False
            n["greedy_stopped_without_answer"] += 1
        else:      # the model's own text: cut after its answer when that is unambiguous, else kept as written
            loser, cut = answer_text(r["greedy"]) or r["greedy"], False
            n["greedy_differs"] += 1
        seen.add(r["problem"])
        out.append(dict(problem=r["problem"], answer=maj, voted=voted, outvoted=other, loser=loser, loser_cut=cut,
                        votes_w=r["agree"], votes_l=lo, weight=(r["agree"] - lo) / len(r["answers"])))
    rng.shuffle(out)
    train, held = out[:a.train], out[a.train:]
    perm = derange(train, rng)
    write = lambda name, rows: Path(f"{a.out}.{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    for k in ("voted", "outvoted"):
        write(k, [dict(problem=x["problem"], solution=x[k]) for x in train])
    write("other", [dict(problem=x["problem"], shown_problem=train[j]["problem"], solution=train[j]["voted"])
                    for x, j in zip(train, perm)])
    pair = lambda x: dict(problem=x["problem"], winner=x["voted"], **{k: x[k] for k in ("loser", "loser_cut", "votes_w", "votes_l", "weight")})
    write("train", map(pair, train))
    write("held", map(pair, held))
    deciles = lambda k: [round(v) for v in st.quantiles([len(x[k]) for x in train], n=10)]
    print(json.dumps(dict(**n, kept=len(out), train=len(train), held=len(held),
                          votes=dict(sorted(Counter(x["votes_w"] for x in out).items())),
                          chars_deciles_voted=deciles("voted"), chars_deciles_outvoted=deciles("outvoted"))))


if __name__ == "__main__":
    main()
