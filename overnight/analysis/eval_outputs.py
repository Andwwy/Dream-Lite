"""Do the training-target artifacts show up in evaluation outputs? Compares B0, dev-stopped and full-budget dreaming.

  python overnight/analysis/eval_outputs.py
"""
import json
import re
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
RUNS = {"B0": R / "baselines/outputs/b0", "dream_devstop": R / "fixes/outputs/dream_devstop",
        "dream_full": R / "dream/outputs/dream_s0_n1", "b3_s0": R / "baselines/outputs/b3_s0"}
PAT = {"helpful_assistant": r"helpful assistant", "answer_is_colon": r"The answer is: ",
       "boxed": r"\\boxed", "no_pred": None}


def stats(path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out = dict(n=len(rows), acc=round(100 * sum(r["correct"] for r in rows) / len(rows), 1),
               median_chars=int(st.median(len(r["text"]) for r in rows)),
               over_2000_chars=sum(len(r["text"]) > 2000 for r in rows))
    for k, p in PAT.items():
        out[k] = sum(r.get("pred") is None for r in rows) if p is None else sum(bool(re.search(p, r["text"])) for r in rows)
    out["text_after_last_box"] = sum(bool(re.search(r"\\boxed\{.*\}[^\n]*\n\s*\S", r["text"], re.S))
                                     for r in rows if "\\boxed" in r["text"])
    return out


for bench in ("math500", "gsm8k"):
    print(bench)
    for name, base in RUNS.items():
        p = Path(f"{base}.{bench}.jsonl")
        if p.exists():
            print(f"  {name:14s}", json.dumps(stats(p)))
