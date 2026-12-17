"""CPU checks of dreamlite/opsd.py with a tiny random Qwen3 model (no GPU, no model download).

Checks 1-6 by jamieYe0317 (branch chengming/opsd, b587154).

  DREAMLITE_DTYPE=float32 python tests/test_opsd.py
"""
import sys, json, math, tempfile, torch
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

# 7. the teacher's prompt is the student's prompt plus one worked example in the examples' own format;
#    nothing else differs, in text and in tokens
from dreamlite import data
prefix4 = ("Problem:\nIf $g(x) = 2x^2+2x-1$, what is $g(2)$?\n\nSolution:\nWe have $g(2) = 8+4-1 = \\boxed{11}.$\n\n"
           "Problem:\nFind $n$ with $n \\equiv 7 \\pmod{5}$.\n\nSolution:\nLet $y = 3^x.$  Then\n\\[y^2 = 4.\\]"
           "Thus $\\boxed{2}$.\n\n")
problem = "What is $1+1$?\n\nGive a number."      # a blank line in the problem is the same for both
for ref, ref_seen in [("$1+1=\\boxed{2}$.", "$1+1=\\boxed{2}$."),
                      ("First,\n\nwe add.\n \n\nSo $\\boxed{2}$. \n", "First,\nwe add.\nSo $\\boxed{2}$."),
                      ("  \\[1+1=2\\]\n\n\n$\\boxed{2}$", "\\[1+1=2\\]\n$\\boxed{2}$")]:
    s, t = opsd.student_prompt(prefix4, problem), opsd.teacher_prompt(prefix4, problem, ref)
    example = f"Problem:\n{problem}\n\nSolution:\n{ref_seen}\n\n"
    assert s == data.math_prompt(prefix4, problem), s
    assert t == prefix4 + example + data.math_prompt("", problem), repr(t)
    assert "Reference" not in t and "Now write" not in t
    # a blank line still always means the end of a problem or a solution
    assert t.count("\n\n") == s.count("\n\n") + example.count("\n\n") == s.count("\n\n") + 2 + problem.count("\n\n")
    ids_s, ids_t, ids_p, ids_e = (tok(x)["input_ids"] for x in (s, t, prefix4, example))
    k = len(ids_p)
    assert ids_s[:k] == ids_p and ids_t == ids_p + ids_e + ids_s[k:], (ids_s, ids_t)
print("ok 7: teacher prompt == student prompt + one worked example (text and tokens)")

# 8. rollouts keep the model's own end-of-text token, nothing after a stop string, and flag only
#    attempts that ran out of tokens
E, max_new = tok.eos_token_id, 8
ids_of = lambda x: tok(x, add_special_tokens=False)["input_ids"]
cases = [  # generated tokens (before the end-of-text fill), what is kept, hit_max
    (ids_of(" x = 2") + [E], ids_of(" x = 2") + [E], False),                    # model stops itself
    ([E], [E], False),                                                          # stops at once
    (ids_of(" so 3.\n\nProblem:"), ids_of(" so 3.\n\nProblem:"), False),         # stop string, then fill
    (ids_of(" 3.\n\nProblem:\n"), ids_of(" 3.\n\nProblem:\n"), False),           # token runs past it
    (ids_of("Problem:"), ids_of("Problem:"), False),                            # "\nProblem:" across the prompt
    (ids_of(" a b c d e\n\nProblem:"), ids_of(" a b c d e\n\nProblem:"), False),  # stop string at the limit
    (ids_of(" a b c d e f g h"), ids_of(" a b c d e f g h"), True),             # limit
    (ids_of(" a b c d e f g") + [E], ids_of(" a b c d e f g") + [E], False),     # end-of-text at the limit
]
assert all(len(g) <= max_new for g, _, _ in cases)


class Fake:
    """generate() returns fixed continuations, filled with end-of-text like the real one."""
    def eval(self): pass

    def generate(self, input_ids, attention_mask, pad_token_id, **kw):
        assert pad_token_id == E and kw["stop_strings"] == data.MATH_STOP and kw["eos_token_id"] == E, kw
        rows = [g for g, _, _ in cases]
        w = max(len(g) for g in rows)
        return torch.cat([input_ids, torch.tensor([g + [E] * (w - len(g)) for g in rows])], 1)


prompts = [opsd.student_prompt(prefix4, "1+1?")] * len(cases)
got, hits = opsd.rollouts(Fake(), tok, prompts, max_new=max_new, temperature=1.1, top_p=1.0, top_k=0,
                          gen_batch=len(cases))
for (g, want, want_hit), c, h in zip(cases, got, hits):
    assert c == want and h == want_hit, (tok.decode(g), tok.decode(c), h)
print(f"ok 8: rollouts keep end-of-text ({len(cases)} cases); hit_max {sum(hits)} of {len(cases)}")

# 9. the same through the real generate(): make end-of-text likely, so some attempts end with it at
#    different points and others run to the limit
class EndLikely(torch.nn.Module):
    def __init__(self, head, bias):
        super().__init__()
        self.head, self.bias = head, bias

    def forward(self, h):
        out = self.head(h)
        out[..., E] = out.max(-1).values + self.bias      # p(end-of-text) at most 1/(1 + 19 e^-bias) after top_k=20
        return out


for l in wrapped.values(): torch.nn.init.zeros_(l.B)      # the draws below must not depend on what the tests above trained
model.lm_head = EndLikely(model.lm_head, 0.3)
model.generation_config.eos_token_id = E          # as in Qwen3-1.7B-Base's config
torch.manual_seed(1)
got, hits = opsd.rollouts(model, tok, [opsd.student_prompt(prefix4, f"{i}+{i}?") for i in range(12)], max_new=10,
                          temperature=1.1, top_p=0.95, top_k=20, gen_batch=6)
ends = [c.index(E) + 1 if E in c else None for c in got]
assert all(e is None or e == len(c) for e, c in zip(ends, got)), got           # nothing after end-of-text
assert all(h == (e is None and len(c) == 10) for e, c, h in zip(ends, got, hits)), (got, hits)
assert any(e is not None and 1 < e < 10 for e in ends) and any(hits), (ends, hits)
print(f"ok 9: real generate: end-of-text kept at {sorted(e for e in ends if e)}; {sum(hits)} hit the limit")

# 10. one training step on such attempts: the end-of-text token is scored, hit_max comes from the flags
torch.manual_seed(2)
logs, rolls = [], []
st = opsd.train_opsd(model, tok, wrapped, refs, prefix4, on_rollouts=rolls.extend, log=logs.append,
                     **dict(kw, steps=1, batch=8, max_new=10, log_rollouts=8))
rec = json.loads(logs[0])
assert rec["hit_max"] == sum(r["hit_max"] for r in rolls) / 8 and math.isfinite(rec["loss"]), (rec, rolls)
assert any(r["completion"].endswith(tok.eos_token) for r in rolls), rolls
print(f"ok 10: a step on attempts ending in end-of-text: {rec}")

# 11. the "other" control: a reference solving a different problem is shown with that problem, then the
#     student's problem follows; without shown_problem the example repeats the student's problem
with tempfile.TemporaryDirectory() as d:
    f = f"{d}/refs.jsonl"
    open(f, "w").write(json.dumps(dict(problem="What is 2+2?", solution="$3+3=\\boxed{6}$.", shown_problem="What is 3+3?"))
                       + "\n" + json.dumps(dict(problem="What is 5+5?", solution="$5+5=\\boxed{10}$.")) + "\n")
    got = {r["problem"]: r for r in opsd.load_refs(f, 0)}
assert got["What is 2+2?"]["shown"] == "What is 3+3?" and got["What is 5+5?"]["shown"] is None, got
t = opsd.teacher_prompt(prefix4, "What is 2+2?", "$3+3=\\boxed{6}$.", "What is 3+3?")
assert t == prefix4 + "Problem:\nWhat is 3+3?\n\nSolution:\n$3+3=\\boxed{6}$.\n\n" + data.math_prompt("", "What is 2+2?"), t
seen = []
real_tp = opsd.teacher_prompt
opsd.teacher_prompt = lambda *x: seen.append(x) or real_tp(*x)
try:
    opsd.train_opsd(model, tok, wrapped, list(got.values()), prefix4, **dict(kw, steps=1, batch=2, max_new=4))
finally:
    opsd.teacher_prompt = real_tp
shown = {x[1]: real_tp(*x).split("Problem:\n")[-2].split("\n\nSolution:")[0] for x in seen}
assert shown == {"What is 2+2?": "What is 3+3?", "What is 5+5?": "What is 5+5?"}, shown
# --step_line adds the old instruction to the teacher's prompt only, word for word, and changes nothing else
old = ("Now write your own step-by-step solution to the same problem, ending with the final answer in \\boxed{}.\n\n")
a, b = (opsd.teacher_prompt(prefix4, "What is 2+2?", "It is $\\boxed{4}$.", None, l) for l in ("", opsd.STEP_LINE))
end = data.math_prompt("", "What is 2+2?")
assert opsd.STEP_LINE == old and b == a[:-len(end)] + old + end and "step-by-step" not in a, b
seen = []
opsd.teacher_prompt = lambda *x: seen.append(x[-1]) or real_tp(*x)
try:
    for l in ("", opsd.STEP_LINE):
        opsd.train_opsd(model, tok, wrapped, list(got.values()), prefix4, line=l, **dict(kw, steps=1, batch=2, max_new=4))
finally:
    opsd.teacher_prompt = real_tp
assert seen == ["", "", old, old], seen
# --line_only: the teacher reads exactly what quiz --step_line next gives the untrained model, and never a reference
nxt, seen = data.STEP_LINES["next"], []
opsd.teacher_prompt = lambda *x: seen.append((x[1], real_tp(*x))) or real_tp(*x)
try:
    opsd.train_opsd(model, tok, wrapped, list(got.values()), prefix4, line=nxt, line_only=True, **dict(kw, steps=1, batch=2, max_new=4))
finally:
    opsd.teacher_prompt = real_tp
assert len(seen) == 2 and all(t == data.math_prompt(prefix4 + nxt, q) for q, t in seen), seen
print("ok 11: the teacher's example shows the problem its reference solves")

# 12. a seed sets its own LoRA start and problem order, and the same seed gives the same ones
with tempfile.TemporaryDirectory() as d:
    f = f"{d}/refs.jsonl"
    open(f, "w").write("".join(json.dumps(dict(problem=f"What is {i}+1?", solution=f"$\\boxed{{{i + 1}}}$.")) + "\n" for i in range(50)))
    order = [[r["problem"] for r in opsd.load_refs(f, s)] for s in (0, 1, 0)]
assert order[0] == order[2] != order[1] and sorted(order[0]) == sorted(order[1]), order
starts = []
for s in (0, 1, 0):
    opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=lambda x: None, **dict(kw, seed=s, steps=1, lr=0.0, max_new=4))
    starts.append(torch.cat([l.A.detach().flatten().clone() for l in wrapped.values()]))
assert torch.equal(starts[0], starts[2]) and (starts[0] - starts[1]).abs().mean() > 1e-3
print("ok 12: seeds differ in LoRA start and problem order")

# 13. a step's loss is the KL summed over the attempts' tokens / the number of those tokens, however it is split up
real_loss, losses = opsd.opsd_loss_sum, []
for mb in (1, 2, 4):
    sums, n_tok, logs = [], [], []

    def spy(m, w, items, **k):
        out = real_loss(m, w, items, **k) * 1000      # the random model's KL is tiny and the log rounds it
        sums.append(out.item()); n_tok.extend(len(c) for *_, c in items)
        return out
    opsd.opsd_loss_sum = spy
    try:
        opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=logs.append,
                        **dict(kw, steps=1, micro_batch=mb, clip=0.0, max_new=10))
    finally:
        opsd.opsd_loss_sum = real_loss
    rec = json.loads(logs[0])
    assert len(n_tok) == 4 and len(sums) == 4 // mb and len(set(n_tok)) > 1, (n_tok, sums)     # attempts of different lengths
    assert rec["loss"] > 0 and abs(rec["loss"] - sum(sums) / sum(n_tok)) < 1e-4, (rec, sums, n_tok)
    losses.append(rec["loss"])
assert max(losses) - min(losses) < 1e-3, losses
print(f"ok 13: loss per token {losses[0]}, the same for micro-batches of 1, 2 and 4")

# 14. --init: student and teacher both start from the earlier cycle's model, and the teacher stays there
torch.manual_seed(5)
init = {n: (torch.randn_like(l.A) * 0.1, torch.randn_like(l.B) * 0.1) for n, l in wrapped.items()}
for n, l in wrapped.items():
    l.A.data.copy_(init[n][0]); l.B.data.copy_(init[n][1])
with torch.no_grad(): at_init = base_logits(ids)
logs, seen = [], []


def spy(m, w, items, **k):
    with torch.no_grad():
        with opsd.lora_off(w, k["start"]): seen.append(base_logits(ids))
        seen.append(base_logits(ids))
    return real_loss(m, w, items, **k)


opsd.opsd_loss_sum = spy
try:      # an empty line makes the two prompts the same, so only the models can differ
    opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=logs.append, line="", line_only=True, init=init,
                    **dict(kw, steps=3, micro_batch=4, clip=0.0, lr=1e-2, max_new=6))
    opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=logs.append, line=nxt, line_only=True, init=init,
                    **dict(kw, steps=3, micro_batch=4, clip=0.0, lr=1e-2, max_new=6))
finally:
    opsd.opsd_loss_sum = real_loss
assert json.loads(logs[0])["loss"] == 0, logs[0]                                   # same model, same prompt
assert all(torch.allclose(t, at_init, atol=1e-5) for t in seen[::2])               # the teacher never moves
assert torch.allclose(seen[7], at_init, atol=1e-5) and (seen[-1] - at_init).abs().max() > 1e-3   # the student starts there and moves
assert all(l.fixed is None for l in wrapped.values()) and (at_init - ref0).abs().max() > 1e-3
print("ok 14: with --init the teacher is the earlier cycle's model throughout")

# 15. the student never reads the step-by-step line; only the teacher does
sp, real_ro = [], opsd.rollouts
opsd.rollouts = lambda m, t, prompts, **k: sp.extend(prompts) or real_ro(m, t, prompts, **k)
try:
    opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=lambda x: None, line=nxt, line_only=True, **dict(kw, steps=1, batch=2, max_new=4))
finally:
    opsd.rollouts = real_ro
assert sp and all(nxt not in p for p in sp), sp
print("ok 15: the student answers without the line")

# 16. a run with --init that is stopped and started again goes on from the saved weights, not from the init
states, ikw = {}, dict(kw, steps=4, lr=1e-2, max_new=6)
opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=lambda x: None, line=nxt, line_only=True, init=init,
                on_save=lambda k, st: states.__setitem__(k, copy.deepcopy(st)), **ikw)
w = {n: l.B.detach().clone() for n, l in wrapped.items()}
opsd.train_opsd(model, tok, wrapped, refs, prefix4, log=lambda x: None, line=nxt, line_only=True, init=init, resume=states[2], **ikw)
assert max((l.B - w[n]).abs().max().item() for n, l in wrapped.items()) < 1e-6
print("ok 16: stopping and starting again with --init changes nothing")
