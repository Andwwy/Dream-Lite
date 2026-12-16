"""Checks of the training-set builders (curate, teachable, refilter) on tiny made-up records. No model, no GPU.

  python tests/test_sets.py
"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dreamlite.curate import curate

tmp = Path(tempfile.mkdtemp())
run = lambda mod, *args: subprocess.run([sys.executable, "-m", mod, *map(str, args)], cwd=ROOT, check=True,
                                        capture_output=True, text=True).stdout
dump = lambda path, rows: path.write_text("".join(json.dumps(r) + "\n" for r in rows))
load = lambda path: [json.loads(l) for l in path.read_text().splitlines()]

# 1. a text that boxes one answer and then rambles into another problem with another box is dropped, not cut into
#    shape; a usable one ends at the sentence holding its answer
ramble = "So $x = 3$, giving $\\boxed{3}$. Now the next problem: if $y + 1 = 5$, then $y = \\boxed{4}$."
clean = "Add: $2 + 2 = \\boxed{4}$. We are done, and the check $4 - 2 = 2$ holds, so it is $\\boxed{4}$."
out, st = curate([dict(problem="p", solution=ramble), dict(problem="q", solution=clean)])
assert [x["problem"] for x in out] == ["q"], out
assert out[0]["solution"] == "Add: $2 + 2 = \\boxed{4}$.", out[0]
assert st["dropped_boxes_disagree"] == 1
print("ok 1: boxes that disagree make a text unusable; a usable one ends at its answer")


def record(problem, answers, texts, greedy_answer, finish=None):
    agree = max(answers.count(a) for a in set(answers) if a)
    maj = max((a for a in answers if a), key=answers.count)
    return dict(problem=problem, majority=maj, agree=agree, majority_idx=[i for i, a in enumerate(answers) if a == maj],
                answers=answers, texts=texts, finish=finish or ["stop"] * len(texts),
                greedy=f"Hence the answer is $\\boxed{{{greedy_answer}}}$.", greedy_finish="stop", greedy_answer=greedy_answer)


sol = lambda ans, pad=0: "We work it out" + " step by step" * pad + f", so the answer is $\\boxed{{{ans}}}$."
# problem A: voted answer 7 (5 of 8); voted texts short and long; outvoted 9 long; one outvoted text with
# disagreeing boxes and one that never finished (both must never be used)
A = record("Problem A: how many apples are in the basket?", ["7"] * 5 + ["9", "8", None],
           [sol(7), sol(7, 40), sol(7), sol(7), sol(7), sol(9, 38), "Here $\\boxed{8}$, then the next problem $\\boxed{2}$.",
            sol(8, 2)], "9", finish=["stop"] * 7 + ["length"])
A["answers"][6] = "2"                      # the last box decides the recorded answer
B = record("Problem B: what is the remainder of the large number?", ["12"] * 6 + ["13", "14"],
           [sol(12, k) for k in range(6)] + [sol(13), sol(14)], None)
C = record("Problem C: find the sum of the interior angles of a shape.", ["180"] * 5 + ["360"] * 3,
           [sol(180, k) for k in range(5)] + [sol(360, k) for k in range(3)], "360")
dump(tmp / "g.jsonl", [A, B, C])
print(run("dreamlite.teachable", tmp / "g.jsonl", tmp / "t", "--train", 3))
sets = {k: load(Path(f"{tmp}/t.{k}.jsonl")) for k in ("voted", "outvoted", "other", "train")}
assert len({tuple(x["problem"] for x in s) for s in sets.values()}) == 1, "arms differ in problems or order"
by = {k: {x["problem"]: x for x in s} for k, s in sets.items()}

# 2. the outvoted reference has another answer, is finished, and every box in it agrees
o = by["outvoted"][A["problem"]]["solution"]
assert o.count("\\boxed") == 1 and "{9}" in o, o
print("ok 2: outvoted = a finished, unambiguous solution with another answer")

# 3. of several usable references the pair closest in length is taken (here: the long voted one with the long outvoted one)
v = by["voted"][A["problem"]]["solution"]
assert v == sol(7, 40), v
print("ok 3: voted and outvoted references matched in length")

# 4. 'other': each problem gets the voted solution of another problem, with that problem; each used once
for x in sets["other"]:
    assert x["shown_problem"] != x["problem"] and x["solution"] == by["voted"][x["shown_problem"]]["solution"], x
assert sorted(x["shown_problem"] for x in sets["other"]) == sorted(x["problem"] for x in sets["other"])
print("ok 4: other = a worked example of a different problem, each used once")

# 5. refilter's vote-ignored control keeps the SAME problems as the voted file, with as many finished attempts each
D = record("Problem D: two answers, only one finished.", ["5"] * 5 + ["6"] * 2 + [None], [sol(5)] * 5 + [sol(6)] * 2 + ["cut off"],
           None, finish=["stop"] * 7 + ["length"])
E = record("Problem E: only four votes.", ["1"] * 4 + ["2"] * 4, [sol(1)] * 4 + [sol(2)] * 4, None)
dump(tmp / "s.jsonl", [A, B, C, D, E])
print(run("dreamlite.refilter", tmp / "s.jsonl", tmp / "v.jsonl", "--per_problem", 0, "--control", tmp / "c.jsonl"))
vp, cp = [x["problem"] for x in load(tmp / "v.jsonl")], [x["problem"] for x in load(tmp / "c.jsonl")]
assert vp == cp and set(vp) == {A["problem"], B["problem"], C["problem"], D["problem"]}, (vp, cp)
assert all("cut off" != x["solution"] and "next problem" not in x["solution"] for x in load(tmp / "c.jsonl"))
print("ok 5: the vote-ignored control uses the voted set's problems, finished attempts only")
