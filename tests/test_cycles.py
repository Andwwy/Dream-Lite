"""Dream cycles with fake training and quizzes: when training stops, what is kept, what the next cycle starts from.

  python tests/test_cycles.py
"""
import json, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dreamlite.cycles import main

calls, stopped = [], []
opt = lambda c, k: c[c.index(k) + 1] if k in c else None


class Train:
    """Writes every checkpoint at once, as a trainer that is always ahead of the quiz would."""
    def __init__(self, c, crash_at=None):
        calls.append(c)
        out, tag, steps, every = Path(opt(c, "--out")), opt(c, "--tag"), int(opt(c, "--steps")), int(opt(c, "--save_every"))
        self.returncode, self.tag = None, tag
        for k in range(every, steps, every):
            if crash_at and k >= crash_at:
                self.returncode = 1
                return
            (out / "adapters" / f"{tag}.step{k}.pt").write_text("x")
        (out / "adapters" / f"{tag}.pt").write_text("x")

    def poll(self): return self.returncode
    def terminate(self): stopped.append(self.tag); self.returncode = -15
    def wait(self, t=None): return self.returncode


def fake(out, score, made=1280):
    def call(c):
        calls.append(c)
        tag = opt(c, "--tag")
        put = {"imagine": dict(used=made)} if "dreamlite.imagine" in c else \
            {k: dict(accuracy=v) for k, v in (("quiz", 0 if tag.endswith("_line") else score(tag)), ("quiz_greedy", 0), ("mathtest", 1.0))}
        (Path(out) / "results" / f"{tag}.json").write_text(json.dumps(put))
    return call


def go(score, *more, out=None, popen=Train, made=1280):
    out = out or tempfile.mkdtemp()
    calls.clear(); stopped.clear()
    args = ["--name", "x", "--seed", "2", "--dreams", "/d/all.jsonl", "--steps", "40", "--patience", "512", "--out", out, *more]
    return main(args, call=fake(out, score, made), popen=popen, nap=0), out


mod = lambda m: [c for c in calls if f"dreamlite.{m}" in c]
name = lambda p: p and Path(p).name
# cycle 1 peaks at step 16; cycle 2 never beats it; cycle 3 improves to its last step
S = dict(cycles_base=30, x_s2_c1_k8=35, x_s2_c1_k16=40, x_s2_c1_k24=39, x_s2_c1_k32=40, x_s2_c2_k8=40, x_s2_c2_k16=38,
         x_s2_c3_k8=41, x_s2_c3_k16=42, x_s2_c3_k24=43, x_s2_c3_k32=44, x_s2_c3_k40=45)
log, out = go(S.__getitem__)
ends = [r for r in log if "ended" in r]
# 1. stops 512 problems (2 quizzes) after the best; a tie is not better; a cycle without a better model is dropped
assert [r["best"] for r in ends] == ["x_s2_c1_k16", "x_s2_c1_k16", "x_s2_c3_k40"] and [r["kept"] for r in ends] == [True, False, True], ends
lines = {"x_s2_c1_k16_line", "x_s2_c3_k40_line"}                  # the kept models, scored with the line as well
assert {opt(c, "--tag") for c in mod("quiz")} == set(S) | lines and stopped == ["x_s2_c1", "x_s2_c2", "x_s2_c3"], stopped
print("ok 1: stops after the patience, keeps the best model, drops a cycle that does not help")
# 2. the next cycle dreams with, starts from and is taught by the best model so far
assert [name(opt(c, "--init")) for c in mod("opsd")] == [None, "x_s2_c1.step16.pt", "x_s2_c1.step16.pt"]
assert [name(opt(c, "--adapter")) for c in mod("imagine")] == ["x_s2_c1.step16.pt"] * 2
assert [name(opt(c, "--ref")) for c in mod("opsd")] == ["all.jsonl", "x_s2_c2.problems.jsonl", "x_s2_c3.problems.jsonl"]
assert [opt(c, "--seed") for c in mod("opsd")] == ["201", "202", "203"] and all("--line_only" in c for c in mod("opsd"))
assert {opt(c, "--tag") for c in mod("quiz") if "--step_line" in c} == lines
assert all(name(opt(c, "--adapter")) in (None, opt(c, "--tag").replace("_line", "").replace("_k40", "").replace("_k", ".step") + ".pt") for c in mod("quiz"))
print("ok 2: each cycle starts from the best model so far, with its own dreams")
# 3. a restart repeats nothing and ends the same
again, _ = go(S.__getitem__, out=out)
assert not calls and json.dumps(again, default=str) == json.dumps(log, default=str)
print("ok 3: a restart skips what is finished")
# 4. a crash in training is an error, not an early stop; the deadline ends the run without marking the cycle finished
try:
    go(S.__getitem__, popen=lambda c: Train(c, crash_at=16))
    raise SystemExit("a crash went unnoticed")
except RuntimeError as e:
    assert "exit code 1" in str(e)
log, out = go(S.__getitem__, "--deadline", str(time.time() - 1))
assert len(log) == 1 and not mod("opsd") and not list(Path(out).glob("results/*.ended.json"))
try:
    go(S.__getitem__, made=100)
    raise SystemExit("too few dreams went unnoticed")
except RuntimeError as e:
    assert "only 100 usable" in str(e)
# the deadline passes while the trainer is ahead: no further quiz, and a restart with more time goes on from there
out = tempfile.mkdtemp()
real, calls_before = time.time, []
time.time = lambda: 1000.0 + 100 * len(mod("quiz"))                # every quiz takes 100 s
try:
    log, _ = go(S.__getitem__, "--deadline", "1250", out=out)
finally:
    time.time = real
assert [opt(c, "--tag") for c in mod("quiz")] == ["cycles_base", "x_s2_c1_k8", "x_s2_c1_k16"] and log[-1]["ended"] == "deadline", (log[-1], mod("quiz"))
log, _ = go(S.__getitem__, out=out)
assert [r["best"] for r in log if "ended" in r] == ["x_s2_c1_k16", "x_s2_c1_k16", "x_s2_c3_k40"]
print("ok 4: a crash or too few dreams is an error; nothing starts after the deadline")

# 5. the control: cycle 2 on real MATH-train questions, from a model an earlier run chose, MATH test only for the chosen model
out = tempfile.mkdtemp()
(Path(out) / "results").mkdir()
(Path(out) / "results" / "cot_s2_c1_k16.json").write_text(json.dumps({k: dict(accuracy=v) for k, v in (("quiz", 40), ("quiz_greedy", 48), ("mathtest", 45))}))
R = dict(x_s2_c2_k8=41, x_s2_c2_k16=43, x_s2_c2_k24=42, x_s2_c2_k32=42, x_s2_c2_k16_test=0)
log, out = go(R.__getitem__, "--real", "--first_cycle", "2", "--cycles", "2", "--light", "--start_tag", "cot_s2_c1_k16",
              "--start_adapter", "/a/cot_s2_c1.step16.pt", out=out)
train = mod("opsd")
assert len(train) == 1 and not mod("imagine"), calls
ref = Path(opt(train[0], "--ref"))
rows = [json.loads(l) for l in ref.read_text().splitlines()]
assert ref.name == "x_s2_c2.problems.jsonl" and 6996 <= len(rows) < 7000 and all(set(r) == {"problem"} for r in rows), (ref, len(rows))
assert opt(train[0], "--init") == "/a/cot_s2_c1.step16.pt" and opt(train[0], "--seed") == "202" and "--line_only" in train[0], train[0]
q = {opt(c, "--tag"): "--mathtest" in c for c in mod("quiz")}
assert q == dict(x_s2_c2_k8=False, x_s2_c2_k16=False, x_s2_c2_k24=False, x_s2_c2_k32=False, x_s2_c2_k16_test=True), q
assert opt(mod("quiz")[-1], "--adapter").endswith("x_s2_c2.step16.pt")
end = [r for r in log if "ended" in r]
assert log[0]["tag"] == "cot_s2_c1_k16" and log[0]["quiz"] == 40 and len(end) == 1 and end[0]["best"] == "x_s2_c2_k16" and end[0]["kept"] \
    and end[0]["mathtest"] == 1.0 and end[0]["started_from"] == "cot_s2_c1_k16", (log[0], end)
dev = {r["problem"] for r in __import__("dreamlite.data", fromlist=["x"]).math_train_dev()[1]}
assert not dev & {r["problem"] for r in rows}
print("ok 5: the control trains cycle 2 on real questions without answers, from the given model, and scores MATH test once")
# a real-problems cycle that does not beat the model it started from is dropped, with no MATH test
log, _ = go(dict(x_s2_c2_k8=40, x_s2_c2_k16=39).__getitem__, "--real", "--first_cycle", "2", "--cycles", "2", "--light", "--start_tag", "cot_s2_c1_k16",
            "--start_adapter", "/a/cot_s2_c1.step16.pt", out=(lambda o: ((Path(o) / "results").mkdir(), (Path(o) / "results" / "cot_s2_c1_k16.json").write_text(
                json.dumps({k: dict(accuracy=40) for k in ("quiz", "quiz_greedy", "mathtest")})), o)[2])(tempfile.mkdtemp()))
end = [r for r in log if "ended" in r]
assert not end[0]["kept"] and end[0]["best"] == "cot_s2_c1_k16" and not any("--mathtest" in c for c in mod("quiz")), end
try:
    go(S.__getitem__, "--first_cycle", "2")
    raise SystemExit("--first_cycle without a start model was accepted")
except AssertionError:
    pass
print("ok 6: a control cycle that does not help is dropped; --first_cycle needs a start model")
