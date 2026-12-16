"""CPU checks of dreamlite/opsd.py with a tiny random Qwen3 model (no GPU, no model download).

  DREAMLITE_DTYPE=float32 python tests/test_opsd.py
"""
import sys, json, tempfile, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from dreamlite import opsd
from dreamlite.lora import add_lora, save_adapter
import torch.nn.functional as F

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
model = Qwen3ForCausalLM(cfg).float()
base_logits = lambda ids: model(input_ids=torch.tensor([ids])).logits[0]
ids = tok("Problem:\n1+1?\n\nSolution:\n2")["input_ids"]
with torch.no_grad(): ref0 = base_logits(ids)
wrapped = add_lora(model, 8, 16)

# 1. lora_off gives the base model even after the adapters move
for l in wrapped.values(): torch.nn.init.normal_(l.B, std=0.5)
with torch.no_grad():
    on = base_logits(ids)
    with opsd.lora_off(wrapped): off = base_logits(ids)
assert (on - ref0).abs().max() > 1e-3, "adapter had no effect"
assert torch.allclose(off, ref0, atol=1e-5), "lora_off is not the base model"
print("ok 1: lora_off == base model")

# 2. chunked, checkpointed loss == naive per-example loss; 3. grads only on adapters
sp = [tok("Problem:\nA\n\nSolution:\n")["input_ids"], tok("Problem:\nlonger one here\n\nSolution:\n")["input_ids"]]
tp = [tok("Reference: x\n\nProblem:\nA\n\nSolution:\n")["input_ids"], tok("Ref\n\nProblem:\nlonger one here\n\nSolution:\n")["input_ids"]]
cp = [tok(" so the answer is 3")["input_ids"], tok(" 7 and done\n\nProblem:")["input_ids"]]
items = list(zip(sp, tp, cp))
for clip in (0.0, 0.05, 1e-6):
    loss = opsd.opsd_loss_sum(model, wrapped, items, temperature=1.1, clip=clip, chunk=3)
    naive = 0.0
    for s, t, c in items:
        sl = model(input_ids=torch.tensor([s + c])).logits[0, len(s) - 1:len(s) - 1 + len(c)]
        with torch.no_grad(), opsd.lora_off(wrapped):
            tl = model(input_ids=torch.tensor([t + c])).logits[0, len(t) - 1:len(t) - 1 + len(c)]
        ls, lt = F.log_softmax(sl / 1.1, -1), F.log_softmax(tl / 1.1, -1)
        terms = lt.exp() * (lt - ls)
        naive = naive + (terms.clamp(max=clip) if clip else terms).sum()
    assert torch.allclose(loss, naive, rtol=1e-4, atol=1e-5), (loss.item(), naive.item())
    model.zero_grad(set_to_none=True)
    loss.backward()
    g_lora = sum(p.grad.abs().sum().item() for l in wrapped.values() for p in (l.A, l.B) if p.grad is not None)
    g_base = [n for n, p in model.named_parameters() if p.grad is not None and "base" in n]
    assert g_lora > 0 and not g_base, (g_lora, g_base)
    print(f"ok 2/3 clip={clip}: chunked loss {loss.item():.5f} == naive {naive.item():.5f}; grads only on adapters")

# 4. identical prompts at step 0 (B=0): student == teacher, loss 0
for l in wrapped.values(): torch.nn.init.zeros_(l.B)
same = [(s, s, c) for s, _, c in items]
z = opsd.opsd_loss_sum(model, wrapped, same, temperature=1.1, clip=0.0, chunk=4)
assert abs(z.item()) < 1e-4, z.item()
print("ok 4: student == teacher at step 0 gives zero loss")

# 5. end to end: rollouts, steps, checkpoint saving, stats
refs = [dict(problem=f"What is {i}+{i}?", ref=f"{i}+{i}={2*i}, so $\\boxed{{{2*i}}}$.") for i in range(10)]
saved = []
stats = opsd.train_opsd(model, tok, wrapped, refs, "Problem:\n1+1?\n\nSolution:\n$\\boxed{2}$\n\n", seed=0, steps=4,
                        batch=4, micro_batch=2, refresh=2, lr=1e-3, warmup=0, max_grad_norm=0.1, temperature=1.1,
                        top_p=0.95, top_k=20, max_new=12, gen_batch=3, clip=0.05, chunk=16, max_teacher_len=4096,
                        on_save=lambda k, st: saved.append(k), save_every=2, log=lambda s: print("   ", s))
moved = sum(l.B.abs().sum().item() for l in wrapped.values())
assert stats["steps"] == 4 and stats["rollouts"] == 16 and moved > 0 and saved == [2], (stats, moved, saved)
with tempfile.TemporaryDirectory() as d:
    save_adapter(wrapped, f"{d}/a.pt", 8, 16); assert len(torch.load(f"{d}/a.pt")["weights"]) == len(wrapped)
print("ok 5: end-to-end run", json.dumps(stats))

# 6. resume: stopping at step 2 and continuing from the saved state == one uninterrupted run;
#    rollout samples and per-step length stats are produced
import copy
kw = dict(seed=0, steps=4, batch=4, micro_batch=2, refresh=1, lr=1e-3, warmup=0, max_grad_norm=0.1, temperature=1.1,
          top_p=0.95, top_k=20, max_new=12, gen_batch=3, clip=0.05, chunk=16, max_teacher_len=4096, save_every=2)
prefix = "Problem:\n1+1?\n\nSolution:\n$\\boxed{2}$\n\n"
states, rolls, logs = {}, [], []
full = opsd.train_opsd(model, tok, wrapped, refs, prefix, on_save=lambda k, st: states.__setitem__(k, copy.deepcopy(st)),
                       on_rollouts=rolls.extend, log=logs.append, **kw)
w_full = {n: l.B.detach().clone() for n, l in wrapped.items()}
assert len(rolls) == 4 * 4 and {"completion", "len", "hit_max", "match"} <= set(rolls[0]), rolls[:1]
recs = [json.loads(x) for x in logs]
assert all("max_len" in r and "hit_max" in r for r in recs), recs
for l in wrapped.values(): torch.nn.init.normal_(l.B)          # scramble: resume must restore everything
res_logs = []
again = opsd.train_opsd(model, tok, wrapped, refs, prefix, resume=states[2], log=res_logs.append, **kw)
assert res_logs[0] == "resumed at step 2", res_logs[0]
diff = max((l.B - w_full[n]).abs().max().item() for n, l in wrapped.items())
assert diff < 1e-6, diff
assert full["train_tokens"] == again["train_tokens"], (full, again)
assert [json.loads(x)["loss"] for x in res_logs[1:]] == [r["loss"] for r in recs[2:]], (res_logs, recs)
print(f"ok 6: resume from step 2 matches the uninterrupted run (max weight diff {diff:.1e}); "
      f"{len(rolls)} rollouts logged, last step max_len {recs[-1]['max_len']} hit_max {recs[-1]['hit_max']}")
