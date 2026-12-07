"""Paired comparison of pod runs against b0_pod, as Markdown. CPU only.

  python -m dreamlite.report_pod --dir results/overnight_pod --sets dev,gsmdev \
      --group "big57 fin=big57_fin" --group "n1fm 1p=n1fm_1p_s0,n1fm_1p_s1,n1fm_1p_s2"

Each group is one configuration; several tags in a group are training seeds. Per set: mean accuracy
(± sd over seeds), the difference from b0_pod with a paired bootstrap 95% interval (per-problem
correctness averaged over seeds, 10,000 resamples of problems), and for MATH-style sets the change on
the problems b0_pod answered (reasoning) and on those it left unanswered (mostly learning to box).
"""
import argparse
import json
import statistics
from pathlib import Path

from .report import diff_ci


def load(d, tag, s):
    f = d / "outputs" / f"{tag}.{s}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if s == "mmlu":
        return [dict(correct=float(r["pred"] == r["gold"]), pred=r["pred"]) for r in rows]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/workspace/runs/overnight")
    ap.add_argument("--sets", default="dev,gsmdev")
    ap.add_argument("--b0", default="b0_pod")
    ap.add_argument("--group", action="append", default=[], help="'label=tag1,tag2,...'")
    ap.add_argument("--ref", help="'label=tag1,...': also print each group's paired difference from this group (e.g. a control)")
    a = ap.parse_args()
    d = Path(a.dir)
    sets = a.sets.split(",")
    head = ["Config", "Seeds"]
    for s in sets:
        head += [s, "vs B0 [95% CI]"] + (["answered Δ", "unanswered Δ"] if s not in ("gsmdev", "gsm8k", "mmlu") else [])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    b0 = {s: load(d, a.b0, s) for s in sets}
    row = ["B0 (b0_pod)", "1"]
    for s in sets:
        r = b0[s]
        row += [f"{100 * sum(x['correct'] for x in r) / len(r):.1f}" if r else "-", ""]
        if s not in ("gsmdev", "gsm8k", "mmlu"):
            row += ["", ""]
    print("| " + " | ".join(row) + " |")
    for g in a.group:
        label, tags = g.split("=", 1)
        tags = tags.split(",")
        row = [label, str(len(tags))]
        for s in sets:
            per = [load(d, t, s) for t in tags]
            if b0[s] is None or any(p is None for p in per):
                row += ["-", "-"] + (["-", "-"] if s not in ("gsmdev", "gsm8k", "mmlu") else [])
                continue
            accs = [100 * sum(x["correct"] for x in p) / len(p) for p in per]
            mean = [sum(float(p[i]["correct"]) for p in per) / len(per) for i in range(len(per[0]))]
            base = [float(x["correct"]) for x in b0[s]]
            lo, hi = diff_ci(mean, base)
            m = statistics.mean(accs)
            row += [f"{m:.1f}" + (f" ± {statistics.stdev(accs):.1f}" if len(accs) > 1 else ""),
                    f"{m - 100 * sum(base) / len(base):+.1f} [{lo:+.1f}, {hi:+.1f}]"]
            if s not in ("gsmdev", "gsm8k", "mmlu"):
                ans = [i for i, x in enumerate(b0[s]) if x["pred"] is not None]
                un = [i for i, x in enumerate(b0[s]) if x["pred"] is None]
                da = statistics.mean(sum(p[i]["correct"] for i in ans) for p in per) - sum(base[i] for i in ans)
                du = statistics.mean(sum(p[i]["correct"] for i in un) for p in per) - sum(base[i] for i in un)
                alo, ahi = diff_ci([mean[i] for i in ans], [base[i] for i in ans])
                k = len(ans) / 100
                row += [f"{da:+.1f} [{alo * k:+.0f}, {ahi * k:+.0f}] of {len(ans)}", f"{du:+.1f} of {len(un)}"]
        print("| " + " | ".join(row) + " |")
    if a.ref:
        rl, rt = a.ref.split("=", 1)
        print(f"\nPaired difference from {rl} (seed-averaged per-problem correctness, 95% bootstrap CI):\n")
        print("| Config | " + " | ".join(f"{s} vs {rl}" for s in sets) + " |")
        print("|" + "---|" * (len(sets) + 1))
        for g in a.group:
            label, tags = g.split("=", 1)
            cells = [label]
            for s in sets:
                ref = [load(d, t, s) for t in rt.split(",")]
                per = [load(d, t, s) for t in tags.split(",")]
                if any(p is None for p in ref + per):
                    cells.append("-")
                    continue
                avg = lambda P: [sum(float(p[i]["correct"]) for p in P) / len(P) for i in range(len(P[0]))]
                x, y = avg(per), avg(ref)
                lo, hi = diff_ci(x, y)
                cells.append(f"{100 * (sum(x) - sum(y)) / len(x):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
