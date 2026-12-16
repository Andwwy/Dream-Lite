"""Greedy solutions for saved rehearsal problems, and training sets built from them. No gold answers.

  python -m dreamlite.greedy solve  SAMPLES OUT.greedy.jsonl [--min_agree 4] [--model M]
  python -m dreamlite.greedy build  GREEDY.jsonl OUT.jsonl --mode fix|low [--lo 5 --hi 7] [--per_problem 2]

`solve` decodes each problem greedily with the evaluation prompt (4-shot, boxed) and stores the greedy
text, finish reason and answer next to the saved samples, majority answer and agreement. A greedy solution that
hit the token limit has no answer (rehearse.answer).

`build` modes (the majority answer of the k samples is the label; the greedy answer is never trusted):
  fix  problems in lo..hi whose greedy answer is missing or differs from the majority: the cases where
       majority-of-k beats greedy decoding. Targets: up to per_problem distinct majority samples.
  low  every problem in lo..hi. Target: the greedy solution when its answer equals the majority (a
       low-temperature target, nearly the model's own argmax), else up to per_problem majority samples.
  null every problem in lo..hi with a greedy answer; target: the greedy solution, votes ignored. Training on
       the model's own argmax text carries no new information: it measures what any LoRA perturbation does.
"""
import argparse
import json
import random
from pathlib import Path


def wanted(r, min_agree):
    """Problems worth a greedy solution."""
    return r["agree"] >= min_agree and r["majority"] is not None


def solve(a):
    from . import data
    from .infer import generate, load_llm
    from .rehearse import answer
    rows = [json.loads(l) for l in Path(a.samples).read_text().splitlines() if l]
    rows = [r for r in rows if wanted(r, a.min_agree)]
    train, _ = data.math_train_dev()
    prefix = data.math_prefix(train, "boxed")
    llm = load_llm(a.model)
    outs, st = generate(llm, [data.math_prompt(prefix, r["problem"]) for r in rows], with_finish=True, temperature=0.0,
                        max_tokens=1024, stop=data.MATH_STOP)
    for r, ((t, f),) in zip(rows, outs):
        r["greedy"] = t.strip()
        r["greedy_finish"] = f
        r["greedy_answer"] = answer(t, f)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps(dict(problems=len(rows), **st)), flush=True)


def build(a):
    from .answers import equiv
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in Path(a.greedy).read_text().splitlines() if l]
    rows = [r for r in rows if a.lo <= r["agree"] <= a.hi]
    if a.mode == "null":
        rows = [r for r in rows if r["greedy_answer"] is not None]
    if a.max_problems and len(rows) > a.max_problems:
        rows = rng.sample(rows, a.max_problems)
    out, n_fix, n_greedy_target = [], 0, 0
    for r in rows:
        agrees = r["greedy_answer"] is not None and equiv(r["greedy_answer"], r["majority"])
        if a.mode == "null":
            out.append(dict(problem=r["problem"], solution=r["greedy"]))
            n_greedy_target += 1
            continue
        if a.mode == "fix" and agrees:
            continue
        if a.mode == "low" and agrees:
            out.append(dict(problem=r["problem"], solution=r["greedy"]))
            n_greedy_target += 1
            continue
        n_fix += 1
        seen = set()
        for i in r["majority_idx"]:
            t = r["texts"][i]
            if t in seen:
                continue
            seen.add(t)
            out.append(dict(problem=r["problem"], solution=t))
            if len(seen) >= a.per_problem:
                break
    rng.shuffle(out)
    Path(a.out).write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(json.dumps(dict(mode=a.mode, in_band=len(rows), greedy_disagrees=n_fix, greedy_targets=n_greedy_target,
                          pairs=len(out), lo=a.lo, hi=a.hi)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve")
    s.add_argument("samples")
    s.add_argument("out")
    s.add_argument("--min_agree", type=int, default=4)
    s.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    b = sub.add_parser("build")
    b.add_argument("greedy")
    b.add_argument("out")
    b.add_argument("--mode", choices=["fix", "low", "null"], required=True)
    b.add_argument("--lo", type=int, default=5)
    b.add_argument("--hi", type=int, default=7)
    b.add_argument("--per_problem", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--max_problems", type=int)
    a = ap.parse_args()
    solve(a) if a.cmd == "solve" else build(a)


if __name__ == "__main__":
    main()
