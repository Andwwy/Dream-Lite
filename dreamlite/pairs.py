"""Winner/loser pair training (ScPO, arXiv 2411.04109) on saved rehearsal samples. No gold answers.

  python -m dreamlite.pairs build SAMPLES.greedy.jsonl OUT_PREFIX          -> OUT_PREFIX.train.jsonl, .held.jsonl
  python -m dreamlite.pairs train OUT_PREFIX --seeds 0 --arms win,pair,rand --ckpt_pairs 640

build: the model's 8 solutions of a problem are grouped by final answer. Winner: a random solution of the
largest group (at least --min_votes). Loser: a random *finished* solution of the smallest other group.
Weight = (winner votes - loser votes) / 8; ties weigh 0 and are dropped. Both texts are cut after the answer.

train: loss per pair = weight * [ DPO(winner, loser; beta) + alpha * mean token NLL(winner) ].
  pair  as above
  win   the NLL term alone: winners only, same winners, weights, batches and steps
  rand  as pair, but winner and loser swap roles in a random half of the pairs: votes carry no direction
Steps: by default each step is one length-sorted batch under --batch_tokens (about 6 pairs, fewer when they are
long) and the learning rate is constant after warmup, so the --ckpt_pairs checkpoint (<tag>_a) is a shorter run of
the same configuration; the end of the pass is <tag>_b. With --step_pairs 16 --decay (ScPO's settings) every step
averages 16 random pairs and the learning rate falls to zero on a cosine; use --ckpt_pairs 0 (no <tag>_a) there.
--init ADAPTER: round 2 of ScPO and IRPO. The run starts from the round 1 model and that model is also the DPO reference.
--epochs repeats the pairs in a new order each pass. Before and after, the log-probability of held-out winners
and losers is measured (our version of IRPO, arXiv 2404.19733, Figure 2a).
"""
import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

ARMS = ("win", "pair", "rand")


def digits(a):
    """What is left of an answer without units, bases, commands and letters (40_{10} -> 40)."""
    return re.sub(r"[_^]\{?[^}]*\}?|\\text.*|[a-zA-Z\\{}()]", "", a)


def build(a):
    from .answers import equiv, extract_math, normalize
    from .curate import answer_text
    rng = random.Random(0)
    rows = [json.loads(l) for l in Path(a.samples).read_text().splitlines() if l]
    n, seen, out = Counter(problems=len(rows)), set(), []
    for r in rows:
        if r["majority"] is None or r["agree"] < a.min_votes:
            n["skipped_no_clear_winner"] += 1
            continue
        if r["agree"] == len(r["answers"]):
            n["skipped_unanimous"] += 1
            continue
        if r["problem"] in seen:
            n["skipped_duplicate"] += 1
            continue
        seen.add(r["problem"])
        win, groups = set(r["majority_idx"]), []
        for i, x in enumerate(r["answers"]):
            if i in win or x is None:
                continue
            for g in groups:
                if g[0] == x or equiv(g[0], x):
                    g[1].append(i)
                    break
            else:
                groups.append((x, [i]))
        # the same answer in another notation, or a broken one, is not a loser
        groups = [g for g in groups if "\\boxed" not in g[0] and len(g[0]) <= 25
                  and not (digits(g[0]) and digits(g[0]) == digits(r["majority"]))]

        def pick(idx):
            idx = list(idx)
            rng.shuffle(idx)
            for i in idx:
                t = answer_text(r["texts"][i])
                if t and equiv(normalize(extract_math(t)), r["answers"][i]):
                    return t
        lo = min((len(g[1]) for g in groups), default=None)
        w, l = pick(sorted(win)), pick([i for g in groups if len(g[1]) == lo for i in g[1]]) if groups else None
        if w is None or l is None:
            n["skipped_no_finished_loser"] += 1
            continue
        if lo == r["agree"]:
            n["skipped_tie"] += 1
            continue
        out.append(dict(problem=r["problem"], winner=w, loser=l, votes_w=r["agree"], votes_l=lo,
                        weight=(r["agree"] - lo) / len(r["answers"])))
    rng.shuffle(out)
    for name, part in (("held", out[:a.held]), ("train", out[a.held:])):
        Path(f"{a.out}.{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in part))
    med = lambda k: sorted(len(x[k]) for x in out)[len(out) // 2]
    print(json.dumps(dict(**n, pairs=len(out), held=a.held, train=len(out) - a.held, median_chars_winner=med("winner"),
                          median_chars_loser=med("loser"), by_votes=dict(sorted(Counter(f"{x['votes_w']}v{x['votes_l']}" for x in out).items())))), flush=True)


def train(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .infer import BASE, DTYPE, update_json
    from .lora import add_lora, encode, save_adapter
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = getattr(torch, DTYPE)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base or BASE)
    model = AutoModelForCausalLM.from_pretrained(a.base or BASE, dtype=amp).to(dev)
    wrapped = add_lora(model, a.rank, 2 * a.rank)
    params = [p for l in wrapped.values() for p in (l.A, l.B)]
    head = model.get_output_embeddings()
    pad = tok.pad_token_id or 0
    adapters = Path(a.out) / "adapters"
    adapters.mkdir(parents=True, exist_ok=True)

    def load(name):
        data = []
        for l in Path(f"{a.data}.{name}.jsonl").read_text().splitlines():
            r = json.loads(l)
            w, x = (encode(tok, dict(problem=r["problem"], solution=r[k]), max_len=10 ** 6) for k in ("winner", "loser"))
            if r.get("loser_cut"):                  # it ran into the token limit: no end token, cut to fit
                x = tuple(v[:-1][:1024] for v in x)
            if max(len(w[0]), len(x[0])) <= 1024:
                data.append(dict(w=w, l=x, weight=r["weight"]))
        return data

    def batches(data):
        """Pairs of similar length, capped by padded tokens over both sequences."""
        size = lambda d: max(len(d["w"][0]), len(d["l"][0]))
        out, cur = [], []
        for d in sorted(data, key=size):
            if cur and 2 * (len(cur) + 1) * size(d) > a.batch_tokens:
                out.append(cur)
                cur = []
            cur.append(d)
        return out + [cur]

    def logps(seqs):
        """(sum of solution-token log-probabilities, number of solution tokens) per sequence."""
        L = max(len(s[0]) for s in seqs)
        x = torch.tensor([s[0] + [pad] * (L - len(s[0])) for s in seqs], device=dev)
        y = torch.tensor([s[1] + [-100] * (L - len(s[1])) for s in seqs], device=dev)[:, 1:]
        mask = torch.tensor([[1] * len(s[0]) + [0] * (L - len(s[0])) for s in seqs], device=dev)
        sel = y != -100
        with torch.autocast(dev, dtype=amp):
            h = model.base_model(input_ids=x, attention_mask=mask).last_hidden_state[:, :-1]
            logits = head(h[sel])
        lp = -F.cross_entropy(logits.float(), y[sel], reduction="none")
        row = torch.arange(len(seqs), device=dev)[:, None].expand_as(sel)[sel]
        return torch.zeros(len(seqs), device=dev).index_add_(0, row, lp), sel.sum(1)

    def measure(bs):
        """Log-probabilities of winners and losers of a list of batches, without gradients."""
        model.eval()
        with torch.no_grad():
            for b in bs:
                s, _ = logps([d["w"] for d in b] + [d["l"] for d in b])
                for d, w, l in zip(b, s[:len(b)].tolist(), s[len(b):].tolist()):
                    yield d, w, l

    init = torch.load(a.init, map_location=dev)["weights"] if a.init else None
    assert init is None or init.keys() == wrapped.keys()

    def reset(seed):
        """The starting model: the base (B = 0), or the --init adapter."""
        torch.manual_seed(seed)
        with torch.no_grad():
            for n, l in wrapped.items():
                if init:
                    assert l.A.shape == init[n][0].shape and l.B.shape == init[n][1].shape
                    l.A.copy_(init[n][0])
                    l.B.copy_(init[n][1])
                else:
                    torch.nn.init.kaiming_uniform_(l.A, a=math.sqrt(5))
                    torch.nn.init.zeros_(l.B)

    tr, he = batches(load("train")), batches(load("held"))
    t0 = time.time()
    reset(0)
    for d, w, l in measure(tr + he):            # the starting model's log-probabilities are the DPO reference
        d["ref_w"], d["ref_l"] = w, l
    n_tr = sum(map(len, tr))
    print(json.dumps(dict(train_pairs=n_tr, held_pairs=sum(map(len, he)), batches=len(tr), ref_seconds=round(time.time() - t0, 1))), flush=True)

    def held_out():
        R = list(measure(he))
        m = len(R)
        return dict(winner_change=round(sum(w - d["ref_w"] for d, w, l in R) / m, 3),
                    loser_change=round(sum(l - d["ref_l"] for d, w, l in R) / m, 3),
                    winner_preferred=round(sum(w > l for d, w, l in R) / m, 4),
                    winner_preferred_base=round(sum(d["ref_w"] > d["ref_l"] for d, w, l in R) / m, 4),
                    winner_gained_more=round(sum(w - d["ref_w"] > l - d["ref_l"] for d, w, l in R) / m, 4))

    for seed in map(int, a.seeds.split(",")):
        for arm in a.arms.split(","):
            assert arm in ARMS
            tag = f"{a.prefix}_{arm}_s{seed}"
            reset(seed)
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
            rng = random.Random(seed)                   # same steps in every arm
            steps = []
            for _ in range(a.epochs):                   # a new order every pass
                if a.step_pairs:
                    flat = [d for b in tr for d in b]
                    rng.shuffle(flat)
                    steps += [batches(flat[i:i + a.step_pairs]) for i in range(0, len(flat), a.step_pairs)]
                else:
                    one = [[b] for b in tr]
                    rng.shuffle(one)
                    steps += one
            flip = random.Random(1000 + seed)
            t0, done, hist, saved = time.time(), 0, [], False

            def save(suffix):
                save_adapter(wrapped, adapters / f"{tag}_{suffix}.pt", a.rank, 2 * a.rank)
                st = dict(arm=arm, seed=seed, pairs=done, steps=len(hist), lr=a.lr, beta=a.beta, alpha=a.alpha, rank=a.rank,
                          batch_tokens=a.batch_tokens, step_pairs=a.step_pairs, decay=a.decay, warmup=a.warmup, epochs=a.epochs, data=a.data, init=a.init, seconds=round(time.time() - t0, 1), held_out=held_out(),
                          loss_first=round(sum(hist[:10]) / len(hist[:10]), 4), loss_last=round(sum(hist[-10:]) / len(hist[-10:]), 4))
                update_json(Path(a.out) / "results" / f"{tag}_{suffix}.json", train=st)
                print(f"TRAIN {tag}_{suffix} {json.dumps(st)}", flush=True)
                model.train()

            model.train()
            for step, parts in enumerate(steps):
                size, total = sum(map(len, parts)), 0.0
                f = min(1.0, (step + 1) / a.warmup)
                if a.decay and step >= a.warmup:
                    f = 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / (len(steps) - a.warmup)))
                for g in opt.param_groups:
                    g["lr"] = a.lr * f
                for b in parts:
                    sw = [arm == "rand" and flip.random() < 0.5 for _ in b]
                    W, X = [d["l"] if s else d["w"] for d, s in zip(b, sw)], [d["w"] if s else d["l"] for d, s in zip(b, sw)]
                    wt = torch.tensor([d["weight"] for d in b], device=dev)
                    s, n = logps(W if arm == "win" else W + X)
                    loss = a.alpha * -s[:len(b)] / n[:len(b)]
                    if arm != "win":
                        ref = torch.tensor([(d["ref_l"] - d["ref_w"]) if f else (d["ref_w"] - d["ref_l"]) for d, f in zip(b, sw)], device=dev)
                        loss = loss - F.logsigmoid(a.beta * (s[:len(b)] - s[len(b):] - ref))
                    loss = (wt * loss).sum() / size
                    loss.backward()
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                hist.append(total)
                done += size
                if not saved and 0 < a.ckpt_pairs <= done:
                    saved = True
                    save("a")
            save("b")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("samples")
    b.add_argument("out")
    b.add_argument("--min_votes", type=int, default=4)
    b.add_argument("--held", type=int, default=300)
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--prefix", default="pairs")
    t.add_argument("--arms", default=",".join(ARMS))
    t.add_argument("--seeds", default="0")
    t.add_argument("--ckpt_pairs", type=int, default=640)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup", type=int, default=30)
    t.add_argument("--beta", type=float, default=0.5)
    t.add_argument("--alpha", type=float, default=1.0)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--batch_tokens", type=int, default=3000)
    t.add_argument("--step_pairs", type=int, default=0, help="pairs averaged per step (0: one --batch_tokens batch)")
    t.add_argument("--epochs", type=int, default=1, help="passes over the pairs (ScPO: 10); --decay spans all of them")
    t.add_argument("--decay", action="store_true", help="cosine decay of the learning rate to zero after warmup")
    t.add_argument("--init", help="lora.save_adapter file (same rank) to start from; also the DPO reference")
    t.add_argument("--base")
    t.add_argument("--tokenizer")
    t.add_argument("--out", default="/workspace/runs/overnight")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else train(a)


if __name__ == "__main__":
    main()
