"""GPU check, run first on the pod: does vLLM with the separate adapter give the model we trained,
and how much of the training did the old rounded merge erase?

  python -m dreamlite.check_serving --adapter /workspace/runs/opsd/adapters/X.pt

Next-token log-probabilities after a few 4-shot quiz prompts from:
  train   our LoRA modules on the HF base, in DTYPE under autocast, as opsd.py builds it (the reference)
  vllm    dreamlite.infer.load_llm with the adapter, as evaluate.py and quiz.py now run it
  merged  the old dreamlite.merge: W + (alpha / r) B A rounded to bfloat16
  base    the HF base without adapter (how far training moved the model)
  vllm0   vLLM without adapter, against base (how far the two engines differ on the same weights)
"adapter effect": the slope of what the adapter changes in vLLM (vllm - vllm0) on what it changes in training
(train - base), over the same tokens. Each engine is compared with itself, so their rounding differences drop out:
1 = fully applied, 0 = not applied. Half of each official solution is shown, so most probes are inside a solution.
Distance: largest |log-prob difference| over the reference's top 10 tokens, and how often the top token differs.
Loads one model at a time; a 24 GB GPU is enough.
"""
import argparse
import gc
import os

import torch

from . import data
from .infer import BASE, DTYPE, load_llm
from .lora import load_adapter
from .opsd import autocast, lora_off

TOP = 10


def hf_logprobs(model, tok, prompts):
    out = []
    with torch.no_grad(), autocast():
        for p in prompts:
            ids = torch.tensor([tok(p)["input_ids"]], device=model.device)
            out.append(torch.log_softmax(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1).cpu())
    return out


def merge_in_place(wrapped):
    """Round W + (alpha / r) B A to bfloat16 in the base weights, as lora.merge did. Returns the share of weight
    entries left unchanged, the share of the intended change that survives (projection on it) and the error of
    the applied change relative to the intended one."""
    same = total = dot = norm = err = 0.0
    with torch.no_grad():
        for l in wrapped.values():
            w = l.base.weight
            delta = (l.B.float() @ l.A.float()) * l.scale
            new = (w.float() + delta).to(torch.bfloat16)
            got = new.float() - w.float()
            same += (got == 0).sum().item()
            total += w.numel()
            dot += (got * delta).sum().item()
            norm += (delta * delta).sum().item()
            err += ((got - delta) ** 2).sum().item()
            w.copy_(new)
    return same / total, dot / norm, (err / norm) ** 0.5


def distance(ref, other):
    """(largest |difference| over ref's top tokens, top token differs); other maps token id -> log-prob."""
    top = ref.topk(TOP).indices.tolist()
    diff = max((abs(ref[t].item() - other[t]) for t in top if t in other), default=float("inf"))
    return diff, int(max(other, key=other.get) != top[0])


def report(name, ref, others):
    d = [distance(r, o) for r, o in zip(ref, others)]
    print(f"{name:16s} max |dlogp| {max(x for x, _ in d):.4f}  mean {sum(x for x, _ in d) / len(d):.4f}  "
          f"top token differs {sum(y for _, y in d)}/{len(d)}", flush=True)


def effect_slope(train, base, vllm, vllm0):
    """Least-squares slope of vllm - vllm0 on train - base over the training model's top tokens."""
    xy = xx = 0.0
    for t, b, v, v0 in zip(train, base, vllm, vllm0):
        for i in t.topk(TOP).indices.tolist():
            if i in v and i in v0:
                x = (t[i] - b[i]).item()
                xy += x * (v[i] - v0[i])
                xx += x * x
    return xy / xx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--n", type=int, default=64, help="prompts")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    train_rows, dev = data.math_train_dev()
    prefix = data.math_prefix(train_rows)
    prompts = [data.math_prompt(prefix, r["problem"]) + r["solution"][:len(r["solution"]) // 2] for r in dev[:a.n]]
    tok = AutoTokenizer.from_pretrained(a.base)

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=getattr(torch, DTYPE)).cuda().eval()
    wrapped = load_adapter(model, a.adapter)
    train = hf_logprobs(model, tok, prompts)
    with lora_off(wrapped):
        base = hf_logprobs(model, tok, prompts)
    unchanged, survived, error = merge_in_place(wrapped)
    with lora_off(wrapped):
        merged = hf_logprobs(model, tok, prompts)
    del model, wrapped
    gc.collect()
    torch.cuda.empty_cache()

    from vllm import SamplingParams
    os.environ.setdefault("DREAMLITE_GPU_FRAC", "0.8")   # this process still holds a CUDA context; no effect on numerics
    llm = load_llm(a.base, adapter=a.adapter)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    as_dicts = lambda outs: [{t: lp.logprob for t, lp in o.outputs[0].logprobs[0].items()} for o in outs]
    vllm = as_dicts(llm.generate(prompts, sp, lora_request=llm.lora_request))
    vllm0 = as_dicts(llm.generate(prompts, sp))

    full = lambda xs: [{t: x[t].item() for t in x.topk(20).indices.tolist()} for x in xs]
    print(f"adapter {a.adapter}, {len(prompts)} prompts, dtype {DTYPE}")
    print(f"old merge: {100 * unchanged:.1f}% of weight entries unchanged, {100 * survived:.1f}% of the intended change "
          f"survives (projection), error of the applied change {100 * error:.0f}% of the intended one")
    report("vllm vs train", train, vllm)
    report("merged vs train", train, full(merged))
    report("base vs train", train, full(base))
    report("vllm0 vs base", base, vllm0)
    print(f"adapter effect in vLLM on that in training: slope {effect_slope(train, base, vllm, vllm0):.3f}", flush=True)


if __name__ == "__main__":
    main()
