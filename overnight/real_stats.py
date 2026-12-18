"""Are dreams needed? Cycle 2 on real MATH-train questions against cycle 2 on dreams (POD_LOG.md, 2026-12-17 21:50).

  python overnight/real_stats.py [--real results/runpod_real] [--dream results/gcp]
Per seed both arms start from the same cycle-1 model. MATH test, greedy, the 4,500 problems outside MATH-500, 1,024-token limit.
A control cycle that the quiz did not keep counts as no change: its model is the cycle-1 model.
"dreamed, same pod" is the dreamed model scored again on the pod that ran the control (tag <model>_rp); that is the paired comparison.
One greedy scoring run is not repeatable (about 420 of 4,500 answers flip between two runs of one model on one pod, +-0.5 points),
so each model is scored twice on the pod (<model>_test and _test2, <model>_rp and _rp2) and a problem's score is the mean of the runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from consolidate_stats import M500, fmt

KEEP = [i for i in range(5000) if i not in M500]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="results/runpod_real")
    ap.add_argument("--dream", default="results/gcp")
    a = ap.parse_args(argv)
    R, D = Path(a.real), Path(a.dream)

    def scores(folder, tag):
        p = folder / "outputs" / f"{tag}.mathtest.jsonl"
        if not p.exists():
            return None
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        assert len(rows) == 5000, (tag, len(rows))
        return np.array([float(rows[i]["correct"]) for i in KEEP])

    def mean_runs(folder, *tags):
        got = [x for x in (scores(folder, t) for t in tags) if x is not None]
        runs.append((tags[0], [round(float(100 * x.mean()), 2) for x in got]))
        return np.mean(got, 0) if got else None

    runs = []
    quiz = lambda folder, tag: json.loads((folder / "results" / f"{tag}.json").read_text())["quiz"]["accuracy"]
    pc = lambda x: "missing" if x is None else f"{100 * x.mean():.1f}"
    arms = {k: [] for k in ("start", "real", "dream", "dream_rp")}
    print("| seed | cycle-1 model (start) | real: chosen model | real quiz | real MATH 4,500 | dreamed: chosen model | dreamed quiz | "
          "dreamed MATH 4,500 (afternoon) | dreamed, same pod |\n|" + "---|" * 9)
    for p in sorted(R.glob("results/real_s*.cycles.json")):
        s = int(p.name.split("_s")[1].split(".")[0])
        end = [r for r in json.loads(p.read_text()) if "ended" in r and r["cycle"] == 2]
        if not end:
            print(f"| {s} | not finished |")
            continue
        end = end[-1]
        dlog = {r["cycle"]: r for r in json.loads((D / "results" / f"cot_s{s}.cycles.json").read_text()) if "ended" in r}
        start, dream = dlog[1]["best"], dlog[2]["best"]
        assert end["started_from"] == start, (end, start)
        x = dict(start=scores(D, start), real=mean_runs(R, end["best"] + "_test", end["best"] + "_test2") if end["kept"] else scores(D, start),
                 dream=scores(D, dream), dream_rp=mean_runs(R, dream + "_rp", dream + "_rp2"))
        rq = quiz(R, end["best"]) if end["kept"] else quiz(D, start)
        print(f"| {s} | {start}: quiz {quiz(D, start)}, {pc(x['start'])} | {end['best'] if end['kept'] else 'dropped'} ({end['ended']}) | {rq} | "
              f"{pc(x['real'])} | {dream} | {quiz(D, dream)} | {pc(x['dream'])} | {pc(x['dream_rp'])}"
              + (f", quiz {quiz(R, dream + '_rp')}" if x["dream_rp"] is not None else "") + " |")
        if all(v is not None for k, v in x.items() if k != "dream_rp"):
            for k, v in x.items():
                arms[k].append(v)
    n = len(arms["real"])
    if not n:
        return
    st = {k: np.stack(v) for k, v in arms.items() if all(i is not None for i in v)}
    print(f"\n{n} seeds, means: start {100 * st['start'].mean():.1f}, real {100 * st['real'].mean():.1f}, dreamed {100 * st['dream'].mean():.1f}"
          + (f", dreamed on the same pod {100 * st['dream_rp'].mean():.1f}" if "dream_rp" in st else ""))
    print(f"real - cycle 1, paired:               {fmt(st['real'], st['start'], True)}")
    print(f"dreamed - cycle 1, paired:            {fmt(st['dream'], st['start'], True)}")
    print(f"real - dreamed (afternoon), paired:   {fmt(st['real'], st['dream'], True)}; per seed "
          f"{np.round(100 * (st['real'] - st['dream']).mean(1), 1).tolist()}")
    if "dream_rp" in st:
        print(f"real - dreamed (same pod), paired:    {fmt(st['real'], st['dream_rp'], True)}; per seed "
              f"{np.round(100 * (st['real'] - st['dream_rp']).mean(1), 1).tolist()}")
        print(f"dreamed model, same pod - afternoon:  per seed {np.round(100 * (st['dream_rp'] - st['dream']).mean(1), 2).tolist()}")
    print("\nEach scoring run on the pod, MATH 4,500:", runs)
    print("\nCurve of the control: quiz at each checkpoint")
    for p in sorted(R.glob("results/real_s*.cycles.json")):
        print(p.name.split(".")[0], [(r["problems"], r["quiz"]) for r in json.loads(p.read_text()) if "step" in r])


if __name__ == "__main__":
    main()
