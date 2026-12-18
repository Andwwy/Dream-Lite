"""Table for the HumanEval run (dreamlite/humaneval.py). Plan and hypothesis in POD_LOG.md, 2026-12-17 19:45.

  PYTHONPATH=overnight:. python3 overnight/code_stats.py --dir results/gcp/code

Reads <dir>/outputs/code_base.humaneval.jsonl and code_s<seed>_c2.humaneval.jsonl. pass@1 on the 164 problems, one greedy completion.
The range is interval() from consolidate_stats: luck in the 164 problems and in the training seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from consolidate_stats import fmt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    D = Path(a.dir) / "outputs"

    def load(tag):
        rows = [json.loads(l) for l in (D / f"{tag}.humaneval.jsonl").read_text().splitlines()]
        out = {}
        for v in ("plain", "steps"):
            part = sorted((r for r in rows if r["variant"] == v), key=lambda r: int(r["task_id"].split("/")[1]))
            assert len(part) == 164, (tag, v, len(part))
            out[v] = part
        return out

    base = load("code_base")
    seeds = [s for s in range(6) if (D / f"code_s{s}_c2.humaneval.jsonl").exists()]
    trained = [load(f"code_s{s}_c2") for s in seeds]
    arr = lambda models, v, key="passed": np.array([[float(bool(r[key])) for r in m[v]] for m in models])
    count = lambda models, v, f: [sum(f(r) for r in m[v]) for m in models]
    print(f"HumanEval, 164 problems, pass@1. Untrained: 1 run. After cycle 2: seeds {seeds}.\n")
    print("| prompt | untrained | after cycle 2 (mean) | per seed | cycle 2 - untrained | do not parse (untrained / cycle 2 per seed) | hit 1,024 tokens | timed out |")
    print("|---|---|---|---|---|---|---|---|")
    for v in ("plain", "steps"):
        b, t = arr([base], v), arr(trained, v)
        print(f"| {v} | {100 * b.mean():.1f} | {100 * t.mean():.1f} | {', '.join(f'{100 * x:.1f}' for x in t.mean(1))} | {fmt(t, b, False)} | "
              f"{count([base], v, lambda r: not r['parse_ok'])[0]} / {count(trained, v, lambda r: not r['parse_ok'])} | "
              f"{count([base], v, lambda r: r.get('finish') == 'length')[0]} / {count(trained, v, lambda r: r.get('finish') == 'length')} | "
              f"{count([base], v, lambda r: r['why'] == 'timeout')[0]} / {count(trained, v, lambda r: r['why'] == 'timeout')} |")
    print("\nWith the comment line - without, same model:")
    print(f"  untrained: {fmt(arr([base], 'steps'), arr([base], 'plain'), False)}")
    print(f"  after cycle 2: {fmt(arr(trained, 'steps'), arr(trained, 'plain'), True)}")
    lens = lambda models, v: np.mean([len(r["body"]) for m in models for r in m[v]])
    com = lambda models, v: np.mean([sum(l.strip().startswith("#") for l in r["body"].split("\n")) for m in models for r in m[v]])
    print("\nMean length of the kept function body in characters, and mean number of comment lines in it:")
    for v in ("plain", "steps"):
        print(f"  {v}: untrained {lens([base], v):.0f} chars, {com([base], v):.1f} comment lines; after cycle 2 {lens(trained, v):.0f} chars, {com(trained, v):.1f} comment lines")


if __name__ == "__main__":
    main()
