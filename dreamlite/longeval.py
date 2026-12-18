"""Test-set scores with a long answer limit: one greedy answer per problem, scored at shorter limits too.

  python -m dreamlite.longeval [--adapter ADAPTER.pt] --tag TAG --out DIR [--limits 1024 2048 4096]

Problems: MATH test (5,000) with the usual prompt ("test") and with the step-by-step line before the problem ("test_line", as
dreamlite.quiz --step_line next); and GSM8K test (1,319) with its own 4 examples, as in dreamlite.evaluate.
A greedy answer under a shorter limit is the start of the answer under a longer one, so each answer is written once
with the longest limit and cut to its first L tokens for every shorter limit L.
"""
import argparse
import json
from pathlib import Path

from . import data
from .answers import equiv, extract_math, gsm_number, normalize
from .infer import BASE, _line_tqdm, load_llm, update_json


def cut(text, ids, limit, decode, stop=data.MATH_STOP):
    """The answer as it would have been written with at most `limit` new tokens, and whether the limit cut it off."""
    if len(ids) <= limit:
        return text, False
    t = decode(ids[:limit])
    for s in stop:
        t = t.split(s)[0]
    return t, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limits", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import SamplingParams
    train, dev = data.math_train_dev()
    prefix = data.math_prefix(train, "boxed")
    test = data.math_test()
    rows = [dict(r, split="test", prompt=data.math_prompt(prefix, r["problem"])) for r in test] + [
        dict(r, split="test_line", prompt=data.math_prompt(prefix + data.STEP_LINES["next"], r["problem"])) for r in test]
    assert len(rows) == 10000, len(rows)
    gsm, gp = data.gsm8k("test"), data.gsm_prefix()
    llm = load_llm(a.model, adapter=a.adapter)
    tok = llm.get_tokenizer()
    top, decode = max(a.limits), lambda x: tok.decode(x, skip_special_tokens=True)
    write = lambda prompts, stop: llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=top, stop=stop),
                                               use_tqdm=_line_tqdm, lora_request=llm.lora_request)
    recs = []
    for r, o in zip(rows, write([r["prompt"] for r in rows], data.MATH_STOP)):
        c = o.outputs[0]
        ids, gold = list(c.token_ids), normalize(r["answer"])
        rec = dict(split=r["split"], gold=gold, level=r.get("level"), subject=r.get("type"), tokens=len(ids), finish=c.finish_reason, text=c.text)
        for L in a.limits:
            t, was_cut = cut(c.text, ids, L, decode)
            pred = normalize(extract_math(t))
            rec[f"pred{L}"], rec[f"correct{L}"], rec[f"cut{L}"] = pred, equiv(pred, gold), was_cut or (L == top and c.finish_reason == "length")
        recs.append(rec)
    for r, o in zip(gsm, write([data.gsm_prompt(gp, r["question"]) for r in gsm], data.GSM_STOP)):
        c = o.outputs[0]
        ids = list(c.token_ids)
        rec = dict(split="gsm8k", gold=r["target"], tokens=len(ids), finish=c.finish_reason, text=c.text)
        for L in a.limits:
            t, was_cut = cut(c.text, ids, L, decode, data.GSM_STOP)
            pred = gsm_number(t)
            rec[f"pred{L}"], rec[f"correct{L}"] = pred, pred is not None and abs(pred - r["target"]) < 1e-4
            rec[f"cut{L}"] = was_cut or (L == top and c.finish_reason == "length")
        recs.append(rec)
    (Path(a.out) / "outputs").mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "outputs" / f"{a.tag}.long.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    res = {}
    for split in ("test", "test_line", "gsm8k"):
        part = [x for x in recs if x["split"] == split]
        pct = lambda key: round(100 * sum(bool(x[key]) for x in part) / len(part), 2)
        res[split] = dict(n=len(part), mean_tokens=round(sum(x["tokens"] for x in part) / len(part), 1),
                          **{str(L): dict(accuracy=pct(f"correct{L}"), cut=pct(f"cut{L}"),
                                          no_answer=round(100 * sum(x[f"pred{L}"] is None for x in part) / len(part), 2)) for L in a.limits})
    update_json(Path(a.out) / "results" / f"{a.tag}.json", long=res)
    print(f"LONG {a.tag} {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
