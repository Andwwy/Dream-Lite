"""CPU checks of dreamlite/pairs.py training with a tiny random Qwen3 model (no GPU, no model download).

  DREAMLITE_DTYPE=float32 python tests/test_pairs.py
"""
import json, subprocess, sys, tempfile, torch
from pathlib import Path
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
R = Path(__file__).resolve().parents[1]

t = Path(tempfile.mkdtemp())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
torch.manual_seed(0)
Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)).float().save_pretrained(t / "m")
tok.save_pretrained(t / "m")
rows = [dict(problem=f"What is {i}+{i}?", winner=f"It is $\\boxed{{{2 * i}}}$.", loser=f"We get $\\boxed{{{2 * i + 1}}}$.", weight=0.5) for i in range(20)]
for name, part in (("train", rows), ("held", rows[:6])):
    (t / f"p.{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))


def run(prefix, epochs, arms="pair,win"):
    subprocess.run([sys.executable, "-m", "dreamlite.pairs", "train", t / "p", "--prefix", prefix, "--arms", arms, "--step_pairs", "8", "--decay",
                    "--warmup", "2", "--ckpt_pairs", "0", "--epochs", str(epochs), "--lr", "1e-3", "--base", t / "m", "--out", t], cwd=R, check=True, capture_output=True)
    return {a: json.loads((t / f"results/{prefix}_{a}_s0_b.json").read_text())["train"] for a in arms.split(",")}


one, ten = run("e1", 1), run("e10", 10)
# 1. ten passes are ten times the steps and the pairs; no checkpoint is written on the way
assert (one["pair"]["steps"], one["pair"]["pairs"]) == (3, 20) and (ten["pair"]["steps"], ten["pair"]["pairs"]) == (30, 200), (one, ten)
assert ten["pair"]["epochs"] == 10 and not list((t / "adapters").glob("*_a.pt"))
print("ok 1: --epochs 10 makes 30 steps of 8 over 20 pairs")
# 2. pairs raise the winner over the loser; winners alone raise both
p, w = ten["pair"]["held_out"], ten["win"]["held_out"]
gap = lambda h: h["winner_change"] - h["loser_change"]
assert gap(p) > 1 and gap(p) > 2 * gap(w) and w["winner_change"] > 0 and w["loser_change"] > 0, (p, w)
print(f"ok 2: winner - loser change: pairs {gap(p):.1f}, winners only {gap(w):.1f} (loser {w['loser_change']:+.1f})")
