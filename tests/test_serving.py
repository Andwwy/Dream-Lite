"""CPU checks of serving an adapter beside the base (dreamlite/lora.py, infer.py, quiz.py, evaluate.py,
check_serving.py) with a tiny random Qwen3 model; vLLM is replaced by a stub that records its calls.

  DREAMLITE_DTYPE=float32 python tests/test_serving.py      (uses peft if it can be imported)
"""
import sys, json, types, tempfile, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from dreamlite import lora, infer

tmp = Path(tempfile.mkdtemp())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
torch.manual_seed(0)
# bfloat16 values, as the pod's base; tests compute in float32 so that only the old merge rounds
state = {k: v.to(torch.bfloat16).float() for k, v in Qwen3ForCausalLM(cfg).state_dict().items()}
ids = torch.tensor([tok("Problem:\n1+1?\n\nSolution:\n2 so the answer is \\boxed{2}")["input_ids"]])


def fresh():
    m = Qwen3ForCausalLM(cfg)
    m.load_state_dict(state)
    return m.eval()


def trained(rank, b_std):
    """Our LoRA modules with a random 'trained' B; saved with save_adapter."""
    m = fresh()
    w = lora.add_lora(m, rank, 2 * rank)
    torch.manual_seed(1)
    for l in w.values():
        torch.nn.init.normal_(l.B, std=b_std)
    path = tmp / f"r{rank}_{b_std}.pt"
    lora.save_adapter(w, path, rank, 2 * rank)
    return m, w, path


def peft_model(folder):
    """The PEFT folder loaded by peft itself, or by the PEFT key names if peft is missing."""
    m = fresh()
    try:
        from peft import PeftModel
        return PeftModel.from_pretrained(m, folder).eval(), "peft"
    except ImportError:
        conf = json.loads((Path(folder) / "adapter_config.json").read_text())
        ts, mods = load_file(str(Path(folder) / "adapter_model.safetensors")), dict(m.named_modules())
        with torch.no_grad():
            for k, A in ts.items():
                if ".lora_A." in k:
                    name = k[len("base_model.model."):-len(".lora_A.weight")]
                    B = ts[k.replace("lora_A", "lora_B")]
                    mods[name].weight += (B @ A) * conf["lora_alpha"] / conf["r"]
        return m, "hand loader"


# 1. PEFT folder round trip == our LoRA modules, rank 16 and 64; config and key names as vLLM 0.34 reads them
with torch.no_grad():
    base = fresh()(input_ids=ids).logits
for rank in (16, 64):
    m, w, path = trained(rank, 0.05)
    folder = lora.to_peft(path, tmp / f"peft{rank}", infer.BASE)
    conf = json.loads((Path(folder) / "adapter_config.json").read_text())
    assert conf["r"] == rank and conf["lora_alpha"] == 2 * rank and conf["bias"] == "none" and not conf["use_rslora"]
    assert conf["target_modules"] == sorted(lora.TARGETS) and rank <= infer.MAX_LORA_RANK
    keys = load_file(str(Path(folder) / "adapter_model.safetensors"))
    assert len(keys) == 2 * len(w) and all(k.startswith("base_model.model.model.layers.") for k in keys)
    pm, how = peft_model(folder)
    with torch.no_grad():
        ours, theirs = m(input_ids=ids).logits, pm(input_ids=ids).logits
    moved, err = (ours - base).abs().max().item(), (ours - theirs).abs().max().item()
    assert moved > 1e-2 and err < 1e-4 * moved, (moved, err)
    print(f"ok 1 rank {rank}: PEFT folder ({how}) logits == our LoRA modules (max diff {err:.1e}, adapter moved them {moved:.2f})")

# 2. The old merge erases most of a change of OPSD's size (about 1.5e-5 per weight); kept apart, it survives.
from dreamlite import check_serving
m, w, path = trained(64, 2e-5)                              # A entries ~0.07, 64 terms, scale 2: dW ~1.5e-5
delta = torch.cat([((l.B @ l.A) * l.scale).flatten() for l in w.values()])
print(f"   intended change per weight: median |dW| {delta.abs().median():.1e}")
with torch.no_grad():
    train = m(input_ids=ids).logits
    with check_serving.lora_off(w):
        base = m(input_ids=ids).logits
unchanged, survived, error = check_serving.merge_in_place(w)
with torch.no_grad(), check_serving.lora_off(w):
    merged = m(input_ids=ids).logits
pm, how = peft_model(lora.to_peft(path, tmp / "peft_small", infer.BASE))
with torch.no_grad():
    served = pm(input_ids=ids).logits
moved, kept, lost = [(x - y).abs().mean().item() for x, y in ((train, base), (served, train), (merged, train))]
print(f"   old merge: {100 * unchanged:.1f}% of entries unchanged, {100 * survived:.1f}% of the change survives "
      f"(projection), error {100 * error:.0f}% of the change")
print(f"   mean |logit diff|: training moved {moved:.2e}; separate adapter vs training {kept:.1e}; merge vs training {lost:.2e}")
assert unchanged > 0.5 and error > 0.5 and kept < 1e-3 * moved and lost > 0.3 * moved
print("ok 2: the rounded merge loses much of a small change; the separate adapter keeps it")

# 3. load_llm: same engine with and without adapter; the adapter goes to every generate call
calls = []


class LLM:
    def __init__(self, **kw):
        calls.append(("engine", kw))

    def generate(self, prompts, params, use_tqdm=None, lora_request=None):
        calls.append(("generate", lora_request))
        n = params.kw.get("n", 1)
        c = lambda i: types.SimpleNamespace(text="so \\boxed{2}", finish_reason=("stop", "length")[i % 2], token_ids=[1, 2])
        return [types.SimpleNamespace(outputs=[c(i) for i in range(n)]) for _ in prompts]


class SamplingParams:
    def __init__(self, **kw):
        self.kw = kw


class LoRARequest:
    def __init__(self, name, int_id, path):
        self.name, self.int_id, self.path = name, int_id, path


vllm = types.ModuleType("vllm")
vllm.LLM, vllm.SamplingParams = LLM, SamplingParams
sys.modules["vllm"], sys.modules["vllm.lora"] = vllm, types.ModuleType("vllm.lora")
sys.modules["vllm.lora.request"] = types.SimpleNamespace(LoRARequest=LoRARequest)
_, _, path16 = trained(16, 0.05)
e0, e1 = infer.load_llm(infer.BASE), infer.load_llm(infer.BASE, adapter=path16)
assert calls[0] == calls[1] and calls[0][1]["enable_lora"] and calls[0][1]["max_lora_rank"] == 64, calls
assert e0.lora_request is None and e1.lora_request.int_id == 1
pm, how = peft_model(e1.lora_request.path)
m16 = fresh()
lora.load_adapter(m16, path16)
with torch.no_grad():
    assert torch.allclose(pm(input_ids=ids).logits, m16(input_ids=ids).logits, atol=1e-5)
infer.generate(e1, ["p"], temperature=0.0)
assert calls[-1] == ("generate", e1.lora_request)
print("ok 3: untrained and trained run through identical engine settings; the adapter reaches generate")

# 4. quiz and evaluate take --adapter and save each completion's finish reason; formats otherwise unchanged
from dreamlite import data, quiz, evaluate
rows = [dict(problem=f"{i}+1?", solution="\\boxed{2}", answer=str(i + 2), level="Level 1", type="Algebra") for i in range(3)]
data.math_train_dev = lambda: (rows, rows)
data.math_test = lambda: rows
for mod, args, outs in ((quiz, ["--tag", "t", "--mathtest"], ["t.quiz", "t.quiz_greedy", "t.mathtest"]),
                        (evaluate, ["--tag", "e", "--sets", "dev"], ["e.dev"])):
    calls.clear()
    sys.argv = ["x", "--adapter", str(path16), "--out", str(tmp / "runs")] + args
    mod.main()
    assert all(c[1] is not None for c in calls if c[0] == "generate"), calls
    for o in outs:
        recs = [json.loads(l) for l in (tmp / "runs" / "outputs" / f"{o}.jsonl").read_text().splitlines()]
        assert [r["gold"] for r in recs] == ["2", "3", "4"], recs                 # each problem keeps its own answer
        rec = recs[0]
        k = len(rec["answers"])
        assert rec["finish"] == ["stop", "length", "stop"][:k], rec
print("ok 4: quiz and evaluate apply --adapter and save one finish reason per completion")
