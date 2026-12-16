"""Checks of the ranges in overnight/consolidate_stats.py and of overnight/rescore.py (CPU, seconds).

  PYTHONPATH=. python tests/test_stats.py
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overnight"))
from consolidate_stats import interval

rng = np.random.default_rng(0)
n, S, N = 4500, 3, 400
SD = .0075     # seed-to-seed shift of about 0.75 points beyond per-problem noise, as voted and big57 show on MATH 4,500


def runs(q, shift, g):
    """Greedy runs: problem i right with chance q_i + shift + the run's seed shift."""
    return (rng.random((len(g), n)) < np.clip(q + shift + g[:, None], 0, 1)).astype(float)


def truth(shift, sd, m=2_000_000):
    q, g = rng.beta(.2, .3, m), rng.normal(0, sd, m)
    return 100 * np.clip(q + shift + g, 0, 1).mean()


def coverage(sd):
    """Share of 95% ranges that hold the true difference, over new problems and new seeds each time."""
    t_u, t_c = truth(.04, sd) - truth(0, sd / 3), truth(.04, sd) - truth(.03, sd)
    hit = np.zeros(3)
    for _ in range(N):
        q = rng.beta(.2, .3, n)                       # per-problem chances; mostly near 0 or 1, as in MATH
        g = rng.normal(0, sd, S)                      # a seed's shift, shared by both arms (same init and order)
        a, c = runs(q, .04, g + rng.normal(0, sd / 3, S)), runs(q, .03, g + rng.normal(0, sd / 3, S))
        u = runs(q, 0, rng.normal(0, sd / 3, 3))      # 3 repeats of the untrained model
        _, lo, hi = interval(a, u, False); hit[0] += lo <= t_u <= hi
        _, lo, hi = interval(a, c, True); hit[1] += lo <= t_c <= hi
        d = 100 * (a.mean(0) - u.mean(0)); h = 1.96 * d.std(ddof=1) / n ** .5   # the old range: problems only
        hit[2] += d.mean() - h <= t_u <= d.mean() + h
    return 100 * hit / N


# 1. with seed shifts, the range holds the truth about 95% of the time; the old problems-only range does not
for sd in (SD, 2 * SD):
    cov = coverage(sd)
    print(f"seed shift {100 * sd:.2f} pt: arm vs untrained {cov[0]:.0f}%, voted vs outvoted (paired) {cov[1]:.0f}%, old range {cov[2]:.0f}%")
    assert 91 <= cov[0] <= 99.5 and 91 <= cov[1] <= 99.5, cov
    assert cov[2] < 88, cov
print("ok 1: 95% ranges count seed luck")

# 2. without seed shifts it is not much wider than needed
cov = coverage(0.0)
print(f"no seed shift: {cov[0]:.0f}%, {cov[1]:.0f}%, old {cov[2]:.0f}%")
assert 92 <= cov[0] <= 99.8 and 92 <= cov[1] <= 99.8, cov
print("ok 2: no seed shift, still about 95%")

# 3. rescore re-extracts from saved text with the current scorer and keeps the file layout
import rescore
from dreamlite.answers import normalize
with tempfile.TemporaryDirectory() as d:
    src, out = Path(d) / "x.mathtest.jsonl", Path(d) / "new/x.mathtest.jsonl"
    recs = [dict(pred="\\boxed{6}", gold="6", correct=False, answers=["\\boxed{6}"], text="So $x=6$.\nThe final answer is $\\boxed{6}$."),
            dict(pred="1", gold="1,2", correct=True, answers=["1"], text="The roots are $\\boxed{1}$."),
            dict(pred=None, gold="3", correct=False, answers=[None, "3", "3"], text="no box"),
            dict(gold="6", answers=["\\boxed{6}", None], correct=[False, False], texts=["The final answer is $\\boxed{6}$.", "x"])]
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    s = rescore.regrade((src, out, ["6", "1, 2", "3", "6"]))
    new = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["correct"] for r in new] == [True, False, True, [True, False]], new
    assert new[1]["gold"] == normalize("1, 2") and s["fixed"] == 3 and s["broken"] == 1 and s["from_saved_answers"], s
print("ok 3: rescore", s)

# 4. the decision printed for job 140, on made-up files with known gaps. Every seed has its own level, so pairing voted
#    with another seed's outvoted would show; the old job's files in the same folder must not be read
import contextlib, io, re
import consolidate_stats as cs
KEEP = [i for i in range(5000) if i not in cs.M500]


def decision(voted, outvoted, base=(38, 38)):
    with tempfile.TemporaryDirectory() as d:
        def run(tag, pct):
            right = set(KEEP[:round(45 * pct)])
            Path(d, f"{tag}.mathtest.jsonl").write_text("".join(
                json.dumps(dict(pred="1", correct=i in right)) + "\n" for i in range(5000)))
        for t, p in zip(("c2_base", "c2_base_b"), base): run(t, p)
        for s in range(3):
            run(f"opsd2_voted_s{s}", voted[s]); run(f"opsd2_outvoted_s{s}", outvoted[s]); run(f"opsd2_other_s{s}", 40)
        run("c_base", 90); run("opsd_voted_s0", 1)
        argv, buf = sys.argv, io.StringIO()
        doc = re.search(r"--arms voted=opsd2.*", cs.__doc__).group(0).split()     # the documented command itself
        sys.argv = ["consolidate_stats.py", "--dir", d] + doc
        try:
            with contextlib.redirect_stdout(buf): cs.main()
        finally:
            sys.argv = argv
        return buf.getvalue()


for voted, outvoted, gaps, verdict in [((43, 49, 46), (40, 45, 41), [3.0, 4.0, 5.0], "PASS"),
                                       ((50, 44, 47), (42, 45, 41), [8.0, -1.0, 6.0], "FAIL"),    # one seed is behind
                                       ((43, 49, 46), (42, 47.5, 45), [1.0, 1.5, 1.0], "FAIL"),   # ahead, by less than 2
                                       ((39, 39, 39), (30, 31, 32), [9.0, 8.0, 7.0], "FAIL")]:    # not 2 over untrained
    out = decision(voted, outvoted)
    assert out.count("['c2_base', 'c2_base_b']") == 2 and "untrained 38.0 [38.0, 38.0]" in out, out
    assert f"per seed {gaps}" in out and out.split("RULE (3 seeds)")[1].split("\n")[0].endswith(f"{gaps} -> {verdict}"), out
print("ok 4: PASS/FAIL line and per-seed gaps of the documented job-140 command")
