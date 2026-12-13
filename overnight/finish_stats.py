"""Where does the 100k-token gain come from? Finishing behaviour of base, recipe and control.

  python overnight/finish_stats.py

Reads per-example outputs in results/overnight_pod/outputs/ (git-ignored; synced from the pod).
Recipe = big57_100k (vote-filtered dreams), control = bigany_100k (votes ignored), 8 seeds each.
"""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results/overnight_pod"
L = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
J = lambda tag: json.loads((R / f"results/{tag}.json").read_text())
ARMS = {"recipe": [f"big57_100k_s{s}" for s in range(8)], "control": [f"bigany_100k_s{s}" for s in range(8)],
        "finish": [f"bigrun_100k_s{s}" for s in range(8)]}       # finishing-targeted set, run on 2026-12-13
ARMS = {a: [t for t in ts if (R / f"results/{t}.json").exists()] for a, ts in ARMS.items()}
ARMS = {a: ts for a, ts in ARMS.items() if ts}
m = lambda xs: st.mean(xs)

for s in ("mathtest", "math500", "gsm8k"):
    b0 = L(R / f"outputs/b0_pod.{s}.jsonl")
    n = len(b0)
    nop = [i for i, r in enumerate(b0) if r["pred"] is None]
    has = [i for i, r in enumerate(b0) if r["pred"] is not None]
    jb = J("b0_pod")[s]
    print(f"\n=== {s} (n={n}) ===")
    print(f"base:    acc {jb['accuracy']:.1f} | no answer {len(nop)} ({100 * len(nop) / n:.1f}%) | hit token cap "
          f"{100 * jb['hit_max_tokens']:.1f}% | mean output {jb['mean_output_tokens']:.0f} tokens | "
          f"right on answered {sum(b0[i]['correct'] for i in has)}/{len(has)} = "
          f"{100 * sum(b0[i]['correct'] for i in has) / max(1, len(has)):.1f}%")
    for arm, tags in ARMS.items():
        runs = [L(R / f"outputs/{t}.{s}.jsonl") for t in tags]
        js = [J(t)[s] for t in tags]
        acc = [100 * sum(r["correct"] for r in X) / n for X in runs]
        noans = [sum(r["pred"] is None for r in X) for X in runs]
        # problems base left unanswered
        now_ans = [sum(X[i]["pred"] is not None for i in nop) for X in runs]
        now_right = [sum(bool(X[i]["correct"]) for i in nop) for X in runs]
        # problems base answered
        lost_ans = [sum(X[i]["pred"] is None for i in has) for X in runs]
        ans_delta = [sum(bool(X[i]["correct"]) for i in has) - sum(bool(b0[i]["correct"]) for i in has) for X in runs]
        w2r = [sum(1 for i in has if not b0[i]["correct"] and X[i]["correct"]) for X in runs]
        r2w = [sum(1 for i in has if b0[i]["correct"] and not X[i]["correct"]) for X in runs]
        print(f"{arm:8s} acc {m(acc):.1f} ({m(acc) - jb['accuracy']:+.1f}) | no answer {m(noans):.0f} | hit cap "
              f"{100 * m([j['hit_max_tokens'] for j in js]):.1f}% | mean output {m([j['mean_output_tokens'] for j in js]):.0f} tokens")
        if nop:
            print(f"         of base's {len(nop)} unanswered: now answered {m(now_ans):.0f} ({100 * m(now_ans) / len(nop):.0f}%), "
                  f"now right {m(now_right):.1f} = {100 * m(now_right) / n:+.2f} points; "
                  f"accuracy when newly answered {100 * m(now_right) / m(now_ans):.0f}%")
        print(f"         of base's {len(has)} answered: net {m(ans_delta):+.1f} right = {100 * m(ans_delta) / n:+.2f} points "
              f"(wrong->right {m(w2r):.0f}, right->wrong {m(r2w):.0f}); newly unanswered {m(lost_ans):.0f}")
    if s == "mathtest":
        print("  by level: base no-answer share, then accuracy base -> recipe / control")
        for lv in sorted({r["level"] for r in b0 if r.get("level")}):
            idx = [i for i, r in enumerate(b0) if r.get("level") == lv]
            na = sum(b0[i]["pred"] is None for i in idx)
            ab = 100 * sum(bool(b0[i]["correct"]) for i in idx) / len(idx)
            out = []
            for arm, tags in ARMS.items():
                runs = [L(R / f"outputs/{t}.{s}.jsonl") for t in tags]
                out.append(m([100 * sum(bool(X[i]["correct"]) for i in idx) / len(idx) for X in runs]))
            print(f"    {lv}: n {len(idx)} | base no answer {100 * na / len(idx):.0f}% | {ab:.1f} -> {out[0]:.1f} / {out[1]:.1f}")
