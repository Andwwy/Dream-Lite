"""Does OPSD on voted dreams beat the untrained model and the controls? Rule in POD_LOG.md, 2026-12-16.

Decided on the 4,500 MATH test problems outside MATH-500: voted beats the untrained model by 2+ points and outvoted by
2+ points (averaged over seeds), and beats outvoted in every seed. Written before any score was seen.
  python overnight/consolidate_stats.py                                    # job 130, as saved
  python overnight/consolidate_stats.py --dir results/overnight_pod/outputs_rescored
  python overnight/consolidate_stats.py --arms voted=opsd2_voted_s{} outvoted=opsd2_outvoted_s{} other=opsd2_other_s{} --base c2_base,c2_base_b
A tag with {} is filled with seeds 0-9 that have files; <tag>.mathtest.jsonl, <tag>.quiz.jsonl, <tag>.quiz_greedy.jsonl.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

H = Path(__file__).resolve().parent
M500 = set(json.loads((H / "math500_in_mathtest.json").read_text()))


def interval(a, b, paired):
    """a - b in points with a 95% range that counts luck in the test problems, in the training seeds and in repeated
    runs of the untrained model. a, b: runs x problems arrays of per-problem scores in [0, 1].
    paired: same seeds in both arms; a seed fixes the LoRA init and the order of the training problems, so the
    seed-to-seed spread is taken on a - b per seed. Variance = spread over problems of the run-averaged difference / n
    + spread of the run means / runs, for each arm; t with Satterthwaite df. With 3 seeds a bootstrap over seeds, or
    subtracting the per-problem noise the two terms share, gives ranges that miss the truth 10% of the time when seeds
    shift by 1.5 points; this one stays at 93-98% (same simulation as tests/test_stats.py)."""
    n = a.shape[1]
    d = a.mean(0) - b.mean(0)
    parts = [(d.var(ddof=1) / n, n - 1)] + [(x.mean(1).var(ddof=1) / len(x), len(x) - 1)
                                            for x in ([a - b] if paired else [a, b]) if len(x) > 1]
    v = sum(p for p, _ in parts)
    df = v ** 2 / sum(p ** 2 / k for p, k in parts if p > 0)
    h = stats.t.ppf(.975, df) * v ** .5
    return 100 * d.mean(), 100 * (d.mean() - h), 100 * (d.mean() + h)


def fmt(a, b, paired):
    m, lo, hi = interval(a, b, paired)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(H.parent / "results/overnight_pod/outputs"))
    ap.add_argument("--arms", nargs="+", default=["voted=opsd_voted_s{}", "outvoted=opsd_outvoted_s{}", "pairs=t_pair_s{}_b"])
    ap.add_argument("--base", default="c_base,b0_pod,b0_chk", help="runs of the untrained model; missing ones are skipped")
    a = ap.parse_args()
    O = Path(a.dir)
    rows = lambda t, n: [json.loads(l) for l in (O / f"{t}.{n}.jsonl").read_text().splitlines()]
    arms = {"untrained": a.base.split(",")} | {k: [v.format(s) for s in range(10)] if "{}" in v else [v]
                                               for k, v in (x.split("=") for x in a.arms)}

    def load(kind, score):
        """{arm: (seeds, runs x problems array, tags)} over the runs that have this file."""
        out = {}
        for arm, tags in arms.items():
            have = [(s, t) for s, t in enumerate(tags) if (O / f"{t}.{kind}.jsonl").exists()]
            if have:
                out[arm] = ([s for s, _ in have], np.array([[score(r) for r in rows(t, kind)] for _, t in have], float),
                            [t for _, t in have])
        return out

    def table(D, nan, keep=None):
        """Accuracy per arm, each arm vs untrained, and voted vs each other arm."""
        cut = lambda x: x if keep is None else x[:, keep]
        u = cut(D["untrained"][1])
        for arm, (seeds, x, tags) in D.items():
            x = cut(x)
            line = f"{arm:9} {100 * x.mean():.1f} {[round(100 * float(v), 1) for v in x.mean(1)]}  no answer {100 * cut(nan[arm]).mean():.1f}%"
            print(line + ("" if arm == "untrained" else f"  vs untrained {fmt(x, u, False)}"))
        if "voted" in D:
            sv, xv, _ = D["voted"]
            for arm, (s, x, _) in D.items():
                if arm not in ("untrained", "voted"):
                    both = sorted(set(sv) & set(s))
                    print(f"voted - {arm}: {fmt(cut(xv[[sv.index(k) for k in both]]), cut(x[[s.index(k) for k in both]]), True)}"
                          f"  per seed {[round(100 * float((cut(xv)[sv.index(k)] - cut(x)[s.index(k)]).mean()), 1) for k in both]}")

    T = load("mathtest", lambda r: r["correct"])
    TN = {k: v[1] for k, v in load("mathtest", lambda r: r["pred"] is None).items()}
    n = T["untrained"][1].shape[1]
    sets = {"MATH 4,500 (decides)": np.array([i not in M500 for i in range(n)]), "MATH-500": np.array([i in M500 for i in range(n)])}
    for name, keep in sets.items():
        print(f"\n== {name}, n={keep.sum()}; untrained runs {T['untrained'][2]}; points, 95% range over problems and seeds")
        table(T, TN, keep)

    if "voted" in T and "outvoted" in T:
        keep = sets["MATH 4,500 (decides)"]
        (sv, xv, _), (so, xo, _) = T["voted"], T["outvoted"]
        both = sorted(set(sv) & set(so))
        xv, xo, u = xv[[sv.index(k) for k in both]][:, keep], xo[[so.index(k) for k in both]][:, keep], T["untrained"][1][:, keep]
        vb, vo = interval(xv, u, False), interval(xv, xo, True)
        per = [100 * float((xv[j] - xo[j]).mean()) for j in range(len(both))]
        ok = vb[0] >= 2 and vo[0] >= 2 and min(per) > 0
        print(f"\nRULE ({len(both)} seeds): beats untrained by 2+: {vb[0] >= 2} ({fmt(xv, u, False)}) | beats outvoted by 2+: "
              f"{vo[0] >= 2} ({fmt(xv, xo, True)}) | in every seed: {min(per) > 0} {[round(p, 1) for p in per]} -> {'PASS' if ok else 'FAIL'}")

    for kind, label in (("quiz", "quiz (500), 3 tries averaged"), ("quiz_greedy", "quiz (500), greedy")):
        Q = load(kind, lambda r: np.mean(r["correct"]))
        if "untrained" in Q:
            print(f"\n== {label}; untrained runs {Q['untrained'][2]}")
            table(Q, {k: v[1] for k, v in load(kind, lambda r: np.mean([x is None for x in r["answers"]])).items()})


if __name__ == "__main__":
    main()
