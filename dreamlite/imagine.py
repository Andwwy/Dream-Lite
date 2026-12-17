"""Imagine: the model writes new problems from 4 real MATH train questions.

  python -m dreamlite.imagine --tag dream_s0_n1 --seed 0 --n 4000

Each prompt shows 4 random train questions (never their answers) and the model writes a
fifth. A problem is dropped if it ran into the token cap, is too short or too long, is broken (see
BROKEN), repeats a train problem or an earlier dreamed one, or shares a 13-word sequence with a MATH
test (all 5,000), GSM8K test or quiz problem.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

from . import data
from .infer import BASE, generate, load_llm, update_json

HEADER = "Below are problems from a mathematics competition.\n\n"
# "\nProblem:" also stops at "\n\nProblem:"; the short list leaves room for --stop_par within vLLM's 4 stop strings.
STOP = ["\nProblem:", "\nSolution"]
# Text the model sometimes writes after the problem, which then becomes part of the problem the solver sees.
# Read by eye on nights/big.problems.jsonl: each pattern is chatter, never a sound problem.
BROKEN = {
    # its own answer, or a worked solution
    "has_answer": re.compile(r"\\boxed|\\fbox|\bAnswer\s*:|\b[Tt]he (final )?answer is"),
    # "Here are the solutions to the problems:": the solver then answers the 4 prompt examples too
    "has_solution": re.compile(r"\b[Ss]olutions?\s*:|\b[Hh]ere (is|are) (the |some )?(solutions?|answers?)\b"),
    # "Problem 2:", " Problem:" after a space (the stop string needs a newline), "Problems below", "These problems ..."
    "several_problems": re.compile(r"\bProblems?\b|\b[Tt]hese (are )?(\w+ )?problems\b"
                                   r"|\bthe problems\s*(provided|from|below|above|[:.?])|\bproblems (below|above|from)\b"),
}


def key(text):
    """Text reduced to lower-case letters and digits, to spot near-duplicates."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def ngrams(text, n=13):
    w = text.split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def broken(problem):
    """The name of the first BROKEN pattern the problem matches, or None."""
    return next((name for name, pat in BROKEN.items() if pat.search(problem)), None)


def test_grams(dev):
    """13-word sequences no dreamed problem may share: all of MATH test (MATH-500 is part of it, and the other
    4,500 are the main score), GSM8K test, and the quiz (dev is used for selection)."""
    texts = [r["problem"] for r in data.math_test() + dev] + [r["question"] for r in data.gsm8k("test")]
    return set().union(*map(ngrams, texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4000, help="valid problems wanted")
    ap.add_argument("--oversample", type=float, default=1.8, help="prompts per wanted problem")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter", help="lora.save_adapter file beside --model: a later round dreams with the model so far")
    ap.add_argument("--max_tokens", type=int, default=300)
    ap.add_argument("--levels", help="seed only from these MATH levels, e.g. 4,5 (default: all)")
    ap.add_argument("--stop_par", action="store_true",
                    help="also stop at the first blank line: 42%% of completions run from the problem straight into a "
                         "solution with no marker and hit the token cap (pod log 03:35)")
    ap.add_argument("--save_raw", action="store_true", help="also write <tag>.raw.jsonl: every completion, its finish reason and fate")
    ap.add_argument("--out", default="/workspace/runs/dream")
    a = ap.parse_args()

    out = Path(a.out) / "nights"
    out.mkdir(parents=True, exist_ok=True)
    train, dev = data.math_train_dev()
    pool = [r for r in train if not a.levels or r.get("level") in {f"Level {x}" for x in a.levels.split(",")}]
    rng = random.Random(a.seed)
    prompts = []
    for _ in range(int(a.n * a.oversample)):
        seeds = rng.sample(pool, 4)
        prompts.append(HEADER + "".join(f"Problem:\n{s['problem']}\n\n" for s in seeds) + "Problem:\n")
    llm = load_llm(a.model, adapter=a.adapter)
    t0 = time.time()
    texts, st = generate(llm, prompts, with_finish=True, temperature=1.0, top_p=0.95, max_tokens=a.max_tokens,
                         stop=STOP + (["\n\n"] if a.stop_par else []), seed=a.seed)

    grams = test_grams(dev)
    seen = {key(r["problem"]) for r in train + dev}
    drop = dict(empty_or_short=0, too_long_or_cut_off=0, **{name: 0 for name in BROKEN}, duplicate=0, test_overlap=0)
    problems, raw = [], []
    for ((text, finish),) in texts:
        p = text.strip()
        fate = "kept"
        if len(p) < 20:
            fate = "empty_or_short"
        elif len(p) > 1000 or finish == "length":
            fate = "too_long_or_cut_off"
        elif broken(p):
            fate = broken(p)
        elif key(p) in seen:
            fate = "duplicate"
        elif ngrams(p) & grams:
            fate = "test_overlap"
        else:
            seen.add(key(p))
            problems.append(p)
        if fate != "kept":
            drop[fate] += 1
        if a.save_raw:
            raw.append(dict(text=text, finish=finish, fate=fate))
    if a.save_raw:
        (out / f"{a.tag}.raw.jsonl").write_text("\n".join(json.dumps(x) for x in raw) + "\n")
    valid = len(problems)
    problems = problems[:a.n]
    (out / f"{a.tag}.problems.jsonl").write_text("\n".join(json.dumps(dict(problem=p)) for p in problems) + "\n")
    summary = dict(prompts=len(prompts), stop_par=a.stop_par, valid=valid, used=len(problems), dropped=drop, seed=a.seed,
                   model=a.model, adapter=a.adapter, total_seconds=round(time.time() - t0, 1), **st)
    update_json(Path(a.out) / "results" / f"{a.tag}.json", imagine=summary)
    print(f"[{a.tag}] imagine: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
