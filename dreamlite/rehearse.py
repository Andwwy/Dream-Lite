"""Rehearse and filter: sample k solutions per question and keep the ones the votes agree on.

  B3 (real MATH train questions):  python -m dreamlite.rehearse --tag b3_s0 --seed 0
  Dreaming (invented questions):   python -m dreamlite.rehearse --tag dream_s0_n1 --seed 0 \
                                       --questions runs/dream/nights/dream_s0_n1.problems.jsonl --subdir nights

A question is kept when the largest group of equivalent answers has more than half of the
votes but not all of them (5 to 7 of 8). An attempt that ran into the token limit never finished: it
has no answer and no vote. Up to two solutions with the majority answer are kept
per question. Gold answers are never used for filtering; they are only used afterwards to
report how often the majority answer was right.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import data
from .answers import equiv, extract_math, normalize, vote
from .infer import BASE, generate, load_llm, update_json


def answer(text, finish):
    """The final answer of an attempt; None if it hit the token limit, since then it never gave one."""
    return None if finish == "length" else normalize(extract_math(text))


def tally(problem, texts, finish):
    """The saved record of one problem's k attempts: answers, finish reasons and the vote."""
    answers = [answer(t, f) for t, f in zip(texts, finish)]
    maj, idx = vote(answers)
    return dict(problem=problem, majority=maj, agree=len(idx), majority_idx=idx, answers=answers,
                texts=[t.strip() for t in texts], finish=list(finish))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter", help="lora.save_adapter file beside --model: a later round is solved by the model so far")
    ap.add_argument("--style", default="boxed", choices=["boxed", "minerva"])
    ap.add_argument("--questions", help="jsonl of {problem}; default: the 7,000 MATH train questions")
    ap.add_argument("--subdir", default="b3")
    ap.add_argument("--limit", type=int, help="first N questions only (for testing)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--save_samples", action="store_true",
                    help="also write <tag>.samples.jsonl: every sampled solution and its extracted answer")
    ap.add_argument("--out", default="/workspace/runs/baselines")
    a = ap.parse_args()

    out = Path(a.out) / a.subdir
    out.mkdir(parents=True, exist_ok=True)
    train, _ = data.math_train_dev()
    prefix = data.math_prefix(train, a.style)
    rows = [json.loads(l) for l in Path(a.questions).read_text().splitlines() if l] if a.questions else train
    rows = rows[:a.limit] if a.limit else rows
    has_gold = "answer" in rows[0]
    llm = load_llm(a.model, adapter=a.adapter)
    t0 = time.time()
    outs, st = generate(llm, [data.math_prompt(prefix, r["problem"]) for r in rows], n=a.k, with_finish=True,
                        temperature=0.8, max_tokens=a.max_tokens, stop=data.MATH_STOP, seed=a.seed)

    t1 = time.time()
    lo, hi = a.k // 2 + 1, a.k - 1
    hist, right, kept, recs, samples = Counter(), defaultdict(int), [], [], []
    for r, o in zip(rows, outs):
        s = tally(r["problem"], *zip(*o))
        maj, idx = s["majority"], s["majority_idx"]
        if a.save_samples:
            samples.append(s)
        ok = equiv(maj, normalize(r["answer"])) if has_gold else None
        hist[len(idx)] += 1
        right[len(idx)] += bool(ok)
        keep = lo <= len(idx) <= hi
        recs.append(dict(problem=r["problem"], majority=maj, agree=len(idx), kept=keep,
                         majority_correct=ok, level=r.get("level"), subject=r.get("type")))
        if keep:
            kept += [dict(problem=r["problem"], solution=s["texts"][i]) for i in idx[:2]]
    (out / f"{a.tag}.all.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    (out / f"{a.tag}.kept.jsonl").write_text("\n".join(json.dumps(x) for x in kept) + "\n")
    if a.save_samples:
        (out / f"{a.tag}.samples.jsonl").write_text("\n".join(json.dumps(x) for x in samples) + "\n")
    n_kept = sum(x["kept"] for x in recs)
    summary = dict(questions=len(rows), kept_questions=n_kept, kept_pairs=len(kept),
                   unanimous=hist[a.k], no_majority=sum(v for c, v in hist.items() if c < lo),
                   kept_label_accuracy=round(100 * sum(x["majority_correct"] for x in recs if x["kept"])
                                             / max(1, n_kept), 1) if has_gold else None,
                   by_agreement={str(c): dict(n=hist[c], majority_correct=right[c] if has_gold else None)
                                 for c in range(a.k + 1)},
                   filter_seconds=round(time.time() - t1, 1), total_seconds=round(time.time() - t0, 1),
                   seed=a.seed, k=a.k, adapter=a.adapter, **st)
    update_json(Path(a.out) / "results" / f"{a.tag}.json", rehearse=summary)
    print(f"[{a.tag}] rehearse: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
