"""Table for the test-set evaluation with a long answer limit (dreamlite/longeval.py and dreamlite/mmlu.py). Plan in POD_LOG.md, 2026-12-17 19:10.

  PYTHONPATH=overnight:. python3 overnight/long_stats.py --dir results/gcp/long

Reads <dir>/outputs/<tag>.long.jsonl, <tag>.mmlu.jsonl for the tags long_base and long_s<seed>_c<cycle>.
MATH is reported on the 4,500 test problems outside MATH-500, as everywhere else. "After cycle 3" is the model each seed held when
cycle 3 was over: its cycle-3 model where one was kept (seeds 1, 2, 5), its cycle-2 model where cycle 3 was dropped (seeds 3, 4).
The row is left out when no cycle-3 model was scored, which is the case for the 2026-12-17 run.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from consolidate_stats import M500, fmt

KEEP = [i for i in range(5000) if i not in M500]
DROPPED_C3 = (3, 4)      # began cycle 3 and kept nothing from it: results/gcp/results/cot_s*.cycles.json


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--limits", type=int, nargs="+", default=[1024, 2048, 4096])
    a = ap.parse_args(argv)
    D, top = Path(a.dir) / "outputs", max(a.limits)

    def load(tag):
        rows = [json.loads(l) for l in (D / f"{tag}.long.jsonl").read_text().splitlines()]
        parts = {s: [r for r in rows if r["split"] == s] for s in ("test", "test_line", "gsm8k")}
        assert [len(v) for v in parts.values()] == [5000, 5000, 1319], (tag, {k: len(v) for k, v in parts.items()})
        parts["test"], parts["test_line"] = ([parts[s][i] for i in KEEP] for s in ("test", "test_line"))
        p = D / f"{tag}.mmlu.jsonl"
        if p.exists():
            parts["mmlu"] = [dict(r, **{f"correct{L}": r["pred"] == r["gold"] for L in a.limits}) for r in map(json.loads, p.read_text().splitlines())]
        return parts

    models = {"untrained": {0: load("long_base")}}
    for c in (1, 2, 3):
        got = {s: load(f"long_s{s}_c{c}") for s in range(6) if (D / f"long_s{s}_c{c}.long.jsonl").exists()}
        if c == 3 and got:          # no cycle-3 model was scored in the 2026-12-17 run (stopped to save credit), so there is no such row
            got.update({s: models["after cycle 2"][s] for s in DROPPED_C3 if s in models.get("after cycle 2", {})})
        if got:
            models[f"after cycle {c}"] = dict(sorted(got.items()))

    def arr(name, split, L, key="correct"):
        runs = [m[split] for m in models[name].values() if split in m]
        return np.array([[float(bool(r[f"{key}{L}"])) for r in run] for run in runs]) if runs else None

    names = {"test": "MATH 4,500, usual prompt", "test_line": "MATH 4,500, step-by-step line in the prompt",
             "gsm8k": "GSM8K test (1,319)", "mmlu": "MMLU, 1,000 questions (no answer is written; one score)"}
    for split, title in names.items():
        limits = a.limits if split != "mmlu" else [top]
        print(f"\n### {title}\n| model | runs | " + " | ".join(f"limit {L:,}" for L in limits) + f" | against untrained at {top:,} | "
              + " | ".join(f"cut off at {L:,}" for L in limits if split != "mmlu") + (" | mean tokens |" if split != "mmlu" else ""))
        print("|" + "---|" * (4 + (2 * len(limits) if split != "mmlu" else len(limits) - 1)))
        base = arr("untrained", split, top)
        for name, runs in models.items():
            x = arr(name, split, top)
            if x is None:
                continue
            cells = [f"{100 * arr(name, split, L).mean():.1f}" for L in limits]
            more = []
            if split != "mmlu":
                more = [f"{100 * arr(name, split, L, 'cut').mean():.1f}%" for L in limits]
                more.append(f"{np.mean([r['tokens'] for m in runs.values() for r in m[split]]):.0f}")
            print(f"| {name} | {len(x)} | " + " | ".join(cells) + f" | {'' if name == 'untrained' else fmt(x, base, False)} | " + " | ".join(more) + " |")

    def pair(title, xa, xb):
        if xa is not None and xb is not None and len(xa) == len(xb):
            print(f"{title}: {fmt(xa, xb, len(xa) > 1)}")

    print("\n### Differences (95% range)")
    for name in models:
        for split in ("test", "test_line", "gsm8k"):
            pair(f"{name}, {split}: limit {top:,} - limit {min(a.limits):,}", arr(name, split, top), arr(name, split, min(a.limits)))
        for L in a.limits:
            pair(f"{name}, MATH: with the line - without, limit {L:,}", arr(name, "test_line", L), arr(name, "test", L))
    for c in (2, 3):
        hi, lo = models.get(f"after cycle {c}"), models.get(f"after cycle {c - 1}")
        if hi and lo:
            both = [s for s in hi if s in lo]
            for split in ("test", "gsm8k", "mmlu"):
                if all(split in m[s] for m in (hi, lo) for s in both):
                    x, y = (np.array([[float(bool(r[f"correct{top}"])) for r in m[s][split]] for s in both]) for m in (hi, lo))
                    print(f"cycle {c} - cycle {c - 1}, {split}, paired over {len(both)} seeds: {fmt(x, y, True)}; per seed {np.round(100 * (x - y).mean(1), 1).tolist()}")
    return models


if __name__ == "__main__":
    main()
