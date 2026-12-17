"""On-policy self-distillation (OPSD, Zhao et al. 2026, arXiv 2601.18734) on top of our LoRA.

Written by jamieYe0317 (branch chengming/opsd, b587154); the teacher prompt and the end of an attempt changed on 2026-12-16.

The student writes its own solution from the evaluation prompt (the fixed 4-shot prefix + the
problem), so it trains on exactly the text it will produce at test time. The teacher is the same
model with the adapter switched off (the step-0 policy). It sees the student's prompt with one more
worked example after the 4 fixed ones: the same problem with the reference solution, in exactly the
examples' format ("Problem:\n...\n\nSolution:\n...\n\n"). Nothing else differs: no header, no
instruction. In that format a blank line ends a solution, so blank lines inside the reference
become single line breaks. The attempt keeps the model's own end-of-text token, so stopping is trained.
The loss is the forward KL from teacher to student over the full vocabulary, at every token of the
student's own solution, with each (token, vocabulary entry) term clipped at --clip, summed over the
vocabulary and averaged over tokens. This follows the reference code
(github.com/siyan-zhao/OPSD, opsd_trainer.py, beta=0, fixed_teacher, jsd_token_clip=0.05).

Two kinds of reference, the two OPSD cells of the 2x2 (reference: gold / vote x training: SFT / OPSD):
  gold reference (needs labels):  python -m dreamlite.opsd --ref gold --tag opsd_gold_s0 --seed 0
  vote-winning dream (no labels): python -m dreamlite.opsd --ref results/dream/nights/dream_s0_n1.kept.fm.jsonl \
                                      --tag opsd_dream_s0 --seed 0

The adapter goes to <out>/adapters/<tag>.pt (and <tag>.step<N>.pt every --save_every steps), in the
same format as dreamlite.train, so dreamlite.evaluate --adapter and dreamlite.quiz --adapter work unchanged.
With --resume, every save also writes <tag>.state.pt (adapter, optimizer, RNG, data position), and a
rerun with the same arguments continues from it, so a lost Colab runtime costs at most --save_every steps.
A few full rollouts per step go to <out>/logs/<tag>.rollouts.jsonl.
"""
import argparse
import contextlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import StopStringCriteria

from . import data
from .answers import equiv, extract_math, normalize
from .infer import BASE, DTYPE, update_json
from .lora import add_lora, save_adapter

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Until 2026-12-16 only the teacher read this line. --step_line puts it back, and nothing else, to measure what it did.
STEP_LINE = data.STEP_LINES["same"]


def student_prompt(prefix, problem):
    return data.math_prompt(prefix, problem)


def teacher_prompt(prefix, problem, ref, shown=None, line=""):
    """The student's prompt with the reference as one more worked example, so the reference is the
    only difference. In the examples a blank line always ends a solution; it must here too.
    `shown` is the problem the reference solves when that is not `problem` (the "other" control):
    the example must pair a solution with its own problem.
    `line` goes between the example and the student's problem (empty, or STEP_LINE).
    ref None: no example at all, only `line` (--line_only)."""
    if ref is None:
        return student_prompt(prefix + line, problem)
    ref = re.sub(r"\n\s*\n", "\n", ref.strip())
    return student_prompt(prefix + data.math_prompt("", shown or problem) + ref + "\n\n" + line, problem)


@contextlib.contextmanager
def lora_off(wrapped, start=None):
    """The step-0 policy: every adapter contributes zero, or is back at `start` ({name: (A, B)}, --init)."""
    scales = {n: l.scale for n, l in wrapped.items()}
    for n, l in wrapped.items():
        if start:
            l.fixed = start[n]
        else:
            l.scale = 0.0
    try:
        yield
    finally:
        for n, l in wrapped.items():
            l.scale, l.fixed = scales[n], None


def autocast():
    if DEV == "cuda" and DTYPE in ("float16", "bfloat16"):
        return torch.autocast("cuda", dtype=getattr(torch, DTYPE))
    return contextlib.nullcontext()


def load_refs(ref, seed):
    """[{problem, ref, shown}], one reference per problem; shown is the file's shown_problem (the problem
    the reference solves, if not this one) or None."""
    if ref == "gold":
        rows = [dict(problem=r["problem"], ref=r["solution"], shown=None) for r in data.math_train_dev()[0]]
    else:
        rows, seen = [], set()
        for l in Path(ref).read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r["problem"] not in seen:          # dream files hold 2 majority solutions per problem
                seen.add(r["problem"])
                rows.append(dict(problem=r["problem"], ref=r.get("solution", ""), shown=r.get("shown_problem")))
    random.Random(seed).shuffle(rows)
    return rows


def rollouts(model, tok, prompts, *, max_new, temperature, top_p, top_k, gen_batch):
    """The student's own solutions as token ids, and for each whether it ran out of tokens.

    A finished row is filled with end-of-text tokens, so after dropping that fill a row ended in one
    of three ways: a stop string (kept, nothing after it), the token limit, or the model's own
    end-of-text, which is the first fill token and is kept: it is the model's decision to stop.
    """
    end = tok.eos_token_id
    stop = StopStringCriteria(tok, data.MATH_STOP)  # the rule generate() stops by
    tok.padding_side = "left"
    model.eval()
    out, hit_max = [], []
    for i in range(0, len(prompts), gen_batch):
        enc = tok(prompts[i:i + gen_batch], return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad(), autocast():
            g = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
                               max_new_tokens=max_new, stop_strings=data.MATH_STOP, tokenizer=tok,
                               eos_token_id=end, pad_token_id=end, use_cache=True)
        w = enc["input_ids"].shape[1]
        for b, row in enumerate(g[:, w:].tolist()):
            n = len(row)
            while n and row[n - 1] == end:
                n -= 1
            # generate() asks this only after a new token, so a match must end in one (the prompt
            # itself ends in "\nSolution:\n")
            stopped = n > 0 and bool(stop(g[b:b + 1, :w + n], None)[0])
            hit = n == max_new and not stopped
            out.append(row[:n] if stopped or hit else row[:n + 1])
            hit_max.append(hit)
    return out, hit_max


def kl_sum(s_logits, t_logits, temperature, clip):
    """Sum over tokens and vocabulary of p_T (log p_T - log p_S), each term clipped at `clip`."""
    s = F.log_softmax(s_logits.float() / temperature, -1)
    t = F.log_softmax(t_logits.float() / temperature, -1)
    terms = t.exp() * (t - s)
    if clip:
        terms = terms.clamp(max=clip)
    return terms.sum()


def batch_tensors(seqs):
    """Right-padded ids and attention mask for a list of token-id lists."""
    L = max(len(s) for s in seqs)
    x = torch.tensor([s + [0] * (L - len(s)) for s in seqs], device=DEV)
    m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=DEV)
    return x, m


def gather(h, prompt_lens, comp_lens):
    """Hidden states at the positions that predict each completion token, flattened in order."""
    rows = [h[b, p - 1:p - 1 + c] for b, (p, c) in enumerate(zip(prompt_lens, comp_lens))]
    return torch.cat(rows)


def opsd_loss_sum(model, wrapped, items, *, temperature, clip, chunk, start=None):
    """Summed clipped KL over the completion tokens of `items` (with a graph for the adapters).

    items: [(student_prompt_ids, teacher_prompt_ids, completion_ids)]
    The vocabulary is 152k wide, so logits are made `chunk` tokens at a time and recomputed in
    the backward pass instead of being kept.
    """
    head = model.get_output_embeddings()
    comp = [c for _, _, c in items]
    xs, ms = batch_tensors([s + c for s, _, c in items])
    xt, mt = batch_tensors([t + c for _, t, c in items])
    with autocast():
        hs = model.base_model(input_ids=xs, attention_mask=ms).last_hidden_state
        hs = gather(hs, [len(s) for s, _, _ in items], [len(c) for c in comp])
        with torch.no_grad(), lora_off(wrapped, start):
            ht = model.base_model(input_ids=xt, attention_mask=mt).last_hidden_state
            ht = gather(ht, [len(t) for _, t, _ in items], [len(c) for c in comp])

    def part(a, b):
        with autocast():
            sl = head(a)
            with torch.no_grad():
                tl = head(b)
        return kl_sum(sl, tl, temperature, clip)

    total = hs.new_zeros((), dtype=torch.float32)
    for i in range(0, hs.shape[0], chunk):
        total = total + checkpoint(part, hs[i:i + chunk], ht[i:i + chunk], use_reentrant=False)
    return total


def answer_match(tok, comp_ids, ref):
    """Does the student's boxed answer equal the reference's? (a training-curve diagnostic only)"""
    try:
        a, b = normalize(extract_math(tok.decode(comp_ids))), normalize(extract_math(ref))
        return a is not None and b is not None and bool(equiv(a, b))
    except Exception:
        return False


def train_opsd(model, tok, wrapped, refs, prefix, *, seed, steps, batch, micro_batch, refresh, lr, warmup,
               max_grad_norm, temperature, top_p, top_k, max_new, gen_batch, clip, chunk, max_teacher_len,
               on_save=None, save_every=0, log=print, resume=None, on_rollouts=None, log_rollouts=4, line="", line_only=False, init=None):
    """on_save(step, state): called every save_every steps; state is what `resume` takes to continue.
    on_rollouts(samples): the first log_rollouts rollouts of each generation round, as dicts.
    init: {name: (A, B)}, the model an earlier cycle ended with. The student starts there and so does the teacher,
    which stays there: the teacher is always the model at step 0."""
    torch.manual_seed(seed)
    for l in wrapped.values():                    # re-initialise with this seed, as in lora.train
        nn.init.kaiming_uniform_(l.A, a=math.sqrt(5))
        nn.init.zeros_(l.B)
    if init:
        assert init.keys() == wrapped.keys()
        init = {n: (A.to(wrapped[n].A), B.to(wrapped[n].B)) for n, (A, B) in init.items()}
        with torch.no_grad():
            for n, l in wrapped.items():
                l.A.copy_(init[n][0])             # a different rank raises here
                l.B.copy_(init[n][1])
    params = [p for l in wrapped.values() for p in (l.A, l.B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda" and DTYPE == "float16")
    order, pos, first = list(refs), 0, 0
    queue, history, t0, gen_s = [], [], time.time(), None
    totals = dict(rollouts=0, tokens=0, hit_max=0, match=0, skipped_long=0)
    if resume:
        with torch.no_grad():
            for n, l in wrapped.items():
                A, B = resume["weights"][n]
                l.A.copy_(A)
                l.B.copy_(B)
        opt.load_state_dict(resume["opt"])
        scaler.load_state_dict(resume["scaler"])
        first, pos, queue = resume["step"], resume["pos"], resume["queue"]
        history, totals = resume["history"], resume["totals"]
        t0 = time.time() - resume["seconds"]
        torch.set_rng_state(resume["rng"].cpu())  # main() loads the state onto the GPU
        if DEV == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in resume["cuda_rng"]])
        log(f"resumed at step {first}")

    def state(step):
        return dict(step=step, pos=pos, queue=queue, history=history, totals=totals,
                    seconds=round(time.time() - t0, 1),
                    weights={n: (l.A.detach().cpu(), l.B.detach().cpu()) for n, l in wrapped.items()},
                    opt=opt.state_dict(), scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if DEV == "cuda" else None)

    for step in range(first, steps):
        if not queue:
            take = []
            for _ in range(batch * refresh):
                take.append(order[pos % len(order)])
                pos += 1
            sp = [student_prompt(prefix, r["problem"]) for r in take]
            tg = time.time()
            comps, hits = rollouts(model, tok, sp, max_new=max_new, temperature=temperature, top_p=top_p,
                                   top_k=top_k, gen_batch=gen_batch)
            gen_s = time.time() - tg
            totals["hit_max"] += sum(hits)
            samples = []
            for r, p, c, h in zip(take, sp, comps, hits):
                totals["rollouts"] += 1
                s_ids = tok(p)["input_ids"]
                t_ids = tok(teacher_prompt(prefix, r["problem"], None if line_only else r["ref"], r.get("shown"), line))["input_ids"]
                if len(t_ids) + len(c) > max_teacher_len:
                    totals["skipped_long"] += 1
                    continue
                m = answer_match(tok, c, r["ref"])
                totals["match"] += m
                queue.append((s_ids, t_ids, c, m, h))
                if on_rollouts and len(samples) < log_rollouts:
                    samples.append(dict(step=step + 1, problem=r["problem"], completion=tok.decode(c), len=len(c),
                                        hit_max=h, match=m, ref=r["ref"], shown=r.get("shown")))
            if on_rollouts:
                on_rollouts(samples)
            per = max(1, len(queue) // refresh)
            queue = [queue[i:i + per] for i in range(0, len(queue), per)][:refresh]
        items = queue.pop(0)
        if not items:
            continue
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
        n_tok = sum(len(c) for _, _, c, _, _ in items)
        loss_total = 0.0
        for i in range(0, len(items), micro_batch):
            mb = [(s, t, c) for s, t, c, _, _ in items[i:i + micro_batch]]
            loss = opsd_loss_sum(model, wrapped, mb, temperature=temperature, clip=clip, chunk=chunk, start=init) / n_tok
            scaler.scale(loss).backward()
            loss_total += loss.item()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        totals["tokens"] += n_tok
        lens = [len(c) for _, _, c, _, _ in items]
        rec = dict(step=step + 1, loss=round(loss_total, 5), grad_norm=round(gnorm, 4), examples=len(items),
                   mean_len=round(n_tok / len(items), 1), max_len=max(lens),
                   hit_max=round(sum(h for *_, h in items) / len(items), 3),
                   match=round(sum(m for _, _, _, m, _ in items) / len(items), 3), seconds=round(time.time() - t0, 1))
        if not queue and gen_s is not None:
            rec["gen_seconds"] = round(gen_s, 1)
        history.append(rec)
        log(json.dumps(rec))
        if on_save and save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            on_save(step + 1, state(step + 1))
    k = max(1, len(history) // 10)
    return dict(method="opsd", steps=steps, examples=len(refs), rollouts=totals["rollouts"],
                epochs_done=round(totals["rollouts"] / len(refs), 2), train_tokens=totals["tokens"],
                hit_max_tokens=round(totals["hit_max"] / max(1, totals["rollouts"]), 3),
                skipped_long=totals["skipped_long"],
                answer_match=round(totals["match"] / max(1, totals["rollouts"]), 3),
                loss_first=round(sum(h["loss"] for h in history[:k]) / k, 5),
                loss_last=round(sum(h["loss"] for h in history[-k:]) / k, 5),
                lr=lr, seconds=round(time.time() - t0, 1), trainable_params=sum(p.numel() for p in params),
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if DEV == "cuda" else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="'gold' or a jsonl of {problem, solution} used as the reference")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100, help="the OPSD paper peaks near 100 and collapses after")
    ap.add_argument("--batch", type=int, default=32, help="rollouts per optimizer step")
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--refresh", type=int, default=1,
                    help="generate rollouts for this many steps at once (1 = fully on-policy)")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--max_grad_norm", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.1, help="rollout sampling and KL temperature")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--gen_batch", type=int, default=16)
    ap.add_argument("--clip", type=float, default=0.05, help="per (token, vocabulary entry) clip; 0 = none")
    ap.add_argument("--chunk", type=int, default=256, help="tokens per logits chunk")
    ap.add_argument("--max_teacher_len", type=int, default=4096)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--resume", action="store_true",
                    help="write <tag>.state.pt at every save and continue from it if it exists")
    ap.add_argument("--log_rollouts", type=int, default=4, help="full rollouts logged per step")
    ap.add_argument("--step_line", action="store_true", help="the teacher also reads STEP_LINE (the old instruction)")
    ap.add_argument("--line_only", action="store_true",
                    help="the teacher reads STEP_LINES['next'] and no reference: the prompt of quiz --step_line next. "
                         "--ref then only names the problems (and answer_match in the log)")
    ap.add_argument("--init", help="start student and teacher from this adapter (same rank) instead of the untrained model")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="/workspace/runs/opsd")
    a = ap.parse_args()
    if a.step_line and a.line_only:
        ap.error("--step_line and --line_only are two different teachers")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    if DEV == "cuda" and os.environ.get("DREAMLITE_TRAIN_FRAC"):      # share the card: PyTorch reuses freed memory within this part
        torch.cuda.set_per_process_memory_fraction(float(os.environ["DREAMLITE_TRAIN_FRAC"]))
    tok = AutoTokenizer.from_pretrained(BASE)
    train_rows, _ = data.math_train_dev()
    prefix = data.math_prefix(train_rows)
    refs = load_refs(a.ref, a.seed)
    dtype = getattr(torch, DTYPE) if DEV == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype).to(DEV)
    wrapped = add_lora(model, a.rank, 2 * a.rank)
    if os.environ.get("DREAMLITE_GRAD_CKPT"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out = Path(a.out)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state_path = out / "adapters" / f"{a.tag}.state.pt"
    resume = torch.load(state_path, map_location=DEV, weights_only=False) if a.resume and state_path.exists() else None
    done = resume["step"] if resume else 0
    steps_path, roll_path = out / "logs" / f"{a.tag}.steps.jsonl", out / "logs" / f"{a.tag}.rollouts.jsonl"
    keep = lambda path: [l for l in path.read_text().splitlines()
                         if l.strip() and json.loads(l).get("step", 0) <= done] if done and path.exists() else []
    old_steps, old_rolls = keep(steps_path), keep(roll_path)   # drop lines past the resumed step
    logf, rollf = open(steps_path, "w"), open(roll_path, "w")
    for f, lines in ((logf, old_steps), (rollf, old_rolls)):
        f.write("".join(l + "\n" for l in lines))
        f.flush()

    def log(line):
        print(f"[{a.tag}] {line}", flush=True)
        if line.startswith("{"):
            logf.write(line + "\n")
            logf.flush()

    def on_rollouts(samples):
        rollf.write("".join(json.dumps(x) + "\n" for x in samples))
        rollf.flush()

    def on_save(step, st):
        save_adapter(wrapped, out / "adapters" / f"{a.tag}.step{step}.pt", a.rank, 2 * a.rank)
        if a.resume:
            tmp = state_path.with_suffix(".tmp")
            torch.save(st, tmp)
            os.replace(tmp, state_path)

    stats = train_opsd(model, tok, wrapped, refs, prefix, seed=a.seed, steps=a.steps, batch=a.batch,
                       micro_batch=a.micro_batch, refresh=a.refresh, lr=a.lr, warmup=a.warmup,
                       max_grad_norm=a.max_grad_norm, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                       max_new=a.max_new, gen_batch=a.gen_batch, clip=a.clip, chunk=a.chunk,
                       max_teacher_len=a.max_teacher_len, on_save=on_save, save_every=a.save_every, log=log,
                       resume=resume, on_rollouts=on_rollouts, log_rollouts=a.log_rollouts,
                       line=data.STEP_LINES["next"] if a.line_only else STEP_LINE if a.step_line else "", line_only=a.line_only,
                       init=torch.load(a.init)["weights"] if a.init else None)
    save_adapter(wrapped, out / "adapters" / f"{a.tag}.pt", a.rank, 2 * a.rank)
    stats.update(base=a.base, dtype=DTYPE, seed=a.seed, rank=a.rank, alpha=2 * a.rank, ref=a.ref, batch=a.batch,
                 refresh=a.refresh, temperature=a.temperature, clip=a.clip, max_new=a.max_new, step_line=a.step_line,
                 line_only=a.line_only, init=a.init)
    update_json(out / "results" / f"{a.tag}.json", train=stats)
    state_path.unlink(missing_ok=True)
    print(f"[{a.tag}] train: {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
