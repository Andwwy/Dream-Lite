"""The quiz: the fixed 500 MATH dev problems, gold labels, average score of 3 sampled tries (and greedy).

  python -m dreamlite.quiz [--model BASE] [--adapter ADAPTER.pt] --tag TAG [--mathtest] [--step_line next|same]

--mathtest also scores one greedy try on the full MATH test set, in the same format as dreamlite.evaluate.
--step_line puts the "step-by-step" instruction before the problem (data.STEP_LINES): what the prompt alone gives.
"""
import argparse
import json
from pathlib import Path

from . import data
from .answers import equiv, extract_math, normalize
from .infer import BASE, generate, load_llm, update_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter", help="lora.save_adapter file, applied beside --model as in training")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--mathtest", action="store_true")
    ap.add_argument("--step_line", choices=data.STEP_LINES)
    ap.add_argument("--out", default="/workspace/runs/overnight")
    a = ap.parse_args()
    train, dev = data.math_train_dev()
    prefix = data.math_prefix(train, "boxed") + (data.STEP_LINES[a.step_line] if a.step_line else "")
    prompts = [data.math_prompt(prefix, r["problem"]) for r in dev]
    llm = load_llm(a.model, adapter=a.adapter)
    res = {}
    for name, sampling in (("quiz", dict(temperature=0.8, n=a.tries, seed=0)), ("quiz_greedy", dict(temperature=0.0))):
        outs, st = generate(llm, prompts, with_finish=True, max_tokens=1024, stop=data.MATH_STOP, **sampling)
        recs = []
        for r, o in zip(dev, outs):
            ts = [t for t, _ in o]
            gold, ans = normalize(r["answer"]), [normalize(extract_math(t)) for t in ts]
            recs.append(dict(gold=gold, answers=ans, correct=[equiv(x, gold) for x in ans], level=r.get("level"), texts=ts,
                             finish=[f for _, f in o]))
        (Path(a.out) / "outputs").mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "outputs" / f"{a.tag}.{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        k = len(recs[0]["correct"])
        res[name] = dict(accuracy=round(100 * sum(sum(x["correct"]) for x in recs) / (k * len(recs)), 2), tries=k, n=len(recs),
                         by_try=[round(100 * sum(x["correct"][i] for x in recs) / len(recs), 1) for i in range(k)],
                         no_answer=round(100 * sum(y is None for x in recs for y in x["answers"]) / (k * len(recs)), 2), **st)
    if a.mathtest:
        rows = data.math_test()
        outs, st = generate(llm, [data.math_prompt(prefix, r["problem"]) for r in rows], with_finish=True,
                            max_tokens=1024, stop=data.MATH_STOP, temperature=0.0)
        recs = []
        for r, ((t, f),) in zip(rows, outs):
            gold, pred = normalize(r["answer"]), normalize(extract_math(t))
            recs.append(dict(pred=pred, gold=gold, correct=equiv(pred, gold), answers=[pred], level=r.get("level"),
                             subject=r.get("type"), text=t, finish=[f]))
        (Path(a.out) / "outputs" / f"{a.tag}.mathtest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        res["mathtest"] = dict(accuracy=round(100 * sum(x["correct"] for x in recs) / len(recs), 2), n=len(recs),
                               no_answer=sum(x["pred"] is None for x in recs), **st)
    update_json(Path(a.out) / "results" / f"{a.tag}.json", **res)
    print(f"QUIZ {a.tag} {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
