"""Re-grade every saved MATH test, MATH-500 and quiz output with the current dreamlite/answers.py.

The scorer used in jobs up to 130 took "The final answer is $\\boxed{6}$." as "\\boxed{6}" and let sympy read "1,2" as 1.
Answers are re-extracted from the saved texts and graded against the raw dataset answer (the saved gold is the old
normalisation of it). New files go to results/overnight_pod/outputs_rescored/ (same names; Dream-Lite repo files under
baselines/ and fixes/), old and new accuracy to results/overnight_pod/rescored.json.
  python overnight/rescore.py
MATH-500 rows are matched to MATH test rows by overnight/math500_order.json (MATH-500 itself is not cached here); it was
built from saved outputs (same gold, subject, level and greedy text) and checked against every saved MATH-500 gold.
Vote-of-k files (evaluate.py --k 8) saved only the first text, so their vote is redone from the saved answers
normalised again; answers the old extraction cut wrong cannot be recovered there ("from_saved_answers": true).
"""
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

from dreamlite import data
from dreamlite.answers import equiv, extract_math, normalize, vote

H = Path(__file__).resolve().parent
R = H.parent / "results/overnight_pod"
OUT = R / "outputs_rescored"
SOURCES = {"": R / "outputs", "baselines": H.parent.parent / "Dream-Lite/results/baselines/outputs",
           "fixes": H.parent.parent / "Dream-Lite/results/fixes/outputs"}
SETS = ("mathtest", "math500", "dev", "quiz", "quiz_greedy")    # dev = the quiz problems, greedy, from evaluate.py


def regrade(args):
    path, out, gold = args
    old = [json.loads(l) for l in path.read_text().splitlines()]
    new, saved_only = [], False
    for r, g in zip(old, gold, strict=True):
        g = normalize(g)
        if "texts" in r:                                                    # quiz: every try's text is saved
            ans = [normalize(extract_math(t)) for t in r["texts"]]
            x = dict(r, gold=g, answers=ans, correct=[equiv(a, g) for a in ans])
        elif len(r["answers"]) > 1:                                         # vote of k: only the first text saved
            saved_only = True
            ans = [normalize(extract_math(r["text"]))] + [normalize(a) for a in r["answers"][1:]]
            pred = vote(ans)[0]
            x = dict(r, gold=g, pred=pred, answers=ans, correct=equiv(pred, g))
        else:
            pred = normalize(extract_math(r["text"]))
            x = dict(r, gold=g, pred=pred, answers=[pred], correct=equiv(pred, g))
        new.append(x)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in new))
    acc = lambda rs: round(100 * sum(sum(x["correct"]) / len(x["correct"]) if isinstance(x["correct"], list) else x["correct"]
                                     for x in rs) / len(rs), 2)
    flat = lambda x: x["correct"] if isinstance(x["correct"], list) else [x["correct"]]
    return dict(n=len(new), old=acc(old), new=acc(new), fixed=sum(not a and b for x, y in zip(old, new) for a, b in zip(flat(x), flat(y))),
                broken=sum(a and not b for x, y in zip(old, new) for a, b in zip(flat(x), flat(y))),
                **({"from_saved_answers": True} if saved_only else {}))


def main():
    test = [r["answer"] for r in data.math_test()]
    quiz = [r["answer"] for r in data.math_train_dev()[1]]
    gold = {"mathtest": test, "math500": [test[i] for i in json.loads((H / "math500_order.json").read_text())],
            "dev": quiz, "quiz": quiz, "quiz_greedy": quiz}
    jobs, keys = [], []
    for sub, d in SOURCES.items():
        for p in sorted(d.glob("*.jsonl")):
            tag, kind = p.name[:-len(".jsonl")].rsplit(".", 1)
            if kind in SETS:
                jobs.append((p, OUT / sub / p.name, gold[kind]))
                keys.append(f"{sub or 'overnight_pod'}/{tag}.{kind}")
    with Pool() as pool:
        res = dict(zip(keys, pool.map(regrade, jobs, chunksize=1)))
    scorer = hashlib.sha1((H.parent / "dreamlite/answers.py").read_bytes()).hexdigest()[:12]
    (R / "rescored.json").write_text(json.dumps(dict(scorer_sha1=scorer, files=res), indent=1) + "\n")
    for k, v in res.items():
        print(f"{k:45} {v['old']:6.2f} -> {v['new']:6.2f}  fixed {v['fixed']} broken {v['broken']}")


if __name__ == "__main__":
    main()
