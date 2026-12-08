"""Train a LoRA adapter on (problem, solution) pairs.

  B2, gold solutions:    python -m dreamlite.train --data gold --tag b2_s0 --seed 0 --epochs 3 --save_epochs
  B3, self-labelled:     python -m dreamlite.train --data runs/b3/b3_s0.kept.jsonl --tag b3_s0 --seed 0 --budget_tokens N

--budget_tokens is the fair-comparison rule: every method trains on the same number of tokens.
The adapter goes to <out>/adapters/<tag>.pt (and <tag>.ep<N>.pt with --save_epochs).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch

from . import data
from .infer import BASE, DTYPE, update_json
from .lora import add_lora, save_adapter, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="'gold' or a jsonl of {problem, solution}")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--budget_tokens", type=int)
    ap.add_argument("--budget_sol_tokens", type=int, help="stop after this many labeled solution tokens")
    ap.add_argument("--matched_prompt", action="store_true",
                    help="prepend the exact 4-shot evaluation prefix to every training prompt")
    ap.add_argument("--max_len", type=int, default=None, help="max sequence length (default 2048 if matched_prompt else 1024)")
    ap.add_argument("--grad_accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--save_epochs", action="store_true")
    ap.add_argument("--replay", help="jsonl of {prompt, solution} replay pairs")
    ap.add_argument("--replay_frac", type=float, default=0.2, help="share of training tokens from replay")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_tokens", type=int, default=3000)
    ap.add_argument("--base", default=BASE, help="model the adapter is trained on")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default="/workspace/runs/baselines")
    a = ap.parse_args()

    max_len = a.max_len or (2048 if a.matched_prompt else 1024)
    prefix = ""
    train_rows = None
    if a.matched_prompt or a.data == "gold":
        train_rows = data.math_train_dev()[0]
    if a.matched_prompt:
        prefix = data.math_prefix(train_rows, "boxed")

    if a.data == "gold":
        pairs = [dict(problem=r["problem"], solution=r["solution"]) for r in train_rows
                 if not prefix or f"Problem:\n{r['problem']}\n\nSolution:\n" not in prefix]
    else:
        pairs = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    n_replay = 0
    if a.replay:
        # add replay pairs until they make up replay_frac of the tokens in one pass
        from .lora import encode
        task_tokens = sum(len(encode(tok, p, max_len=max_len, prefix=prefix)[0]) for p in pairs)
        want = a.replay_frac / (1 - a.replay_frac) * task_tokens
        pool = [json.loads(l) for l in Path(a.replay).read_text().splitlines() if l]
        random.Random(a.seed).shuffle(pool)
        got = 0
        for r in pool:
            if got >= want:
                break
            pairs.append(r)
            got += len(encode(tok, r, max_len=max_len)[0])
            n_replay += 1
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=getattr(torch, DTYPE)).cuda()
    wrapped = add_lora(model, a.rank, 2 * a.rank)
    if os.environ.get("DREAMLITE_GRAD_CKPT"):
        # A 16 GB T4 runs out of memory at batch_tokens=3000 (peak 15-16 GB on the RTX 4090).
        # Recomputing activations keeps the same batches and updates, only slower.
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapters = Path(a.out) / "adapters"
    adapters.mkdir(parents=True, exist_ok=True)

    def on_epoch(e):
        if a.save_epochs:
            save_adapter(wrapped, adapters / f"{a.tag}.ep{e}.pt", a.rank, 2 * a.rank)

    t0 = time.time()
    stats = train(model, tok, wrapped, pairs, seed=a.seed, lr=a.lr, batch_tokens=a.batch_tokens, warmup=a.warmup,
                  epochs=a.epochs, budget_tokens=a.budget_tokens, budget_sol_tokens=a.budget_sol_tokens,
                  prefix=prefix, max_len=max_len, grad_accum=a.grad_accum, on_epoch=on_epoch)
    save_adapter(wrapped, adapters / f"{a.tag}.pt", a.rank, 2 * a.rank)
    stats.update(base=a.base, dtype=DTYPE, seed=a.seed, rank=a.rank, alpha=2 * a.rank, data=a.data, replay_examples=n_replay,
                 total_seconds=round(time.time() - t0, 1))
    update_json(Path(a.out) / "results" / f"{a.tag}.json", train=stats)
    print(f"[{a.tag}] train: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
