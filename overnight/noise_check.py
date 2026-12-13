"""Run-to-run noise: the same weights evaluated on 2026-12-07 and again on 2026-12-13 with the same
vLLM / torch / transformers versions. Also the finishing arm against recipe and control, per seed.

  python overnight/noise_check.py
"""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results/overnight_pod"
L = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

print("same weights, two runs: accuracy then -> now | outcomes that flip | no answer then -> now")
for then, now in (("b0_pod", "b0_chk"), ("big57_100k_s0", "big57_100k_s0_chk"), ("bigany_100k_s0", "bigany_100k_s0_chk")):
    for s in ("dev", "gsmdev", "math500", "gsm8k", "mathtest"):
        fa, fb = R / f"outputs/{then}.{s}.jsonl", R / f"outputs/{now}.{s}.jsonl"
        if not (fa.exists() and fb.exists()):
            continue
        a, b = L(fa), L(fb)
        n = len(a)
        flips = sum(bool(x["correct"]) != bool(y["correct"]) for x, y in zip(a, b))
        print(f"  {then:15s} {s:8s} {100 * sum(bool(x['correct']) for x in a) / n:5.1f} -> "
              f"{100 * sum(bool(y['correct']) for y in b) / n:5.1f} | flips {flips:4d} ({100 * flips / n:.1f}%) | "
              f"text differs {sum(x['text'] != y['text'] for x, y in zip(a, b)):4d} | "
              f"no answer {sum(x['pred'] is None for x in a)} -> {sum(y['pred'] is None for y in b)}")

print("\nper-seed accuracy and no-answer count")
ARMS = {"recipe": "big57_100k", "control": "bigany_100k", "finish": "bigrun_100k"}
for s in ("dev", "gsmdev", "math500", "gsm8k", "mathtest"):
    print(f"  {s}")
    for arm, stem in ARMS.items():
        js = [json.loads(p.read_text()) for p in sorted((R / "results").glob(f"{stem}_s?.json"))]
        js = [j[s] for j in js if s in j]
        if not js:
            continue
        acc = [j["accuracy"] for j in js]
        na = [j["no_answer"] for j in js]
        sd = st.stdev(acc) if len(acc) > 1 else 0
        print(f"    {arm:8s} n={len(js)} acc {st.mean(acc):5.2f} +- {sd:.2f} (se {sd / len(acc) ** 0.5:.2f}) {[round(x, 1) for x in acc]} | "
              f"no answer {st.mean(na):.0f} | mean len {st.mean(j['mean_output_tokens'] for j in js):.0f}")
