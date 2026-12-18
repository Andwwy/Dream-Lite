"""Several dream cycles of step-by-step training: no voting, no correct answers.

  python -m dreamlite.cycles --name cot --seed 0 --dreams all_dreams.jsonl --cycles 3

One cycle:
  1. dream   the model so far invents new problems (cycle 1 uses --dreams, the problems the untrained model already invented)
  2. train   opsd --line_only: the student answers with the plain prompt; the teacher is the model this cycle started from,
             reading the same attempt with the step-by-step line before the problem. The student learns to write that way
             without being told.
  3. quiz    every --every steps the saved model takes the quiz. Training stops once --patience problems in a row bring no
             better score. The best saved model is the cycle's result; if none beats the model the cycle started from, the
             cycle is dropped and the next one starts from the same model with new dreams.

The quiz has gold labels: they choose between saved models and decide when to stop, and never reach the training.
MATH test is scored next to every quiz for the report and decides nothing. After a kept cycle its model is also scored with the
line in the prompt (<tag>_line): what the line still adds is all the next cycle's teacher has to teach. It decides nothing either.
Everything is saved under --out; a stopped run continues where it was when started again with the same arguments.

The control "are dreams needed?" (POD_LOG.md, 2026-12-17 21:50):
  python -m dreamlite.cycles --name real --seed 0 --real --first_cycle 2 --cycles 2 --light \
      --start_tag cot_s0_c1_k48 --start_adapter adapters/cot_s0_c1.step48.pt
  --real          every cycle trains on real MATH-train questions (their answers are never read) instead of dreams
  --first_cycle   with --start_tag/--start_adapter: begin at that cycle from a model an earlier run chose; its quiz result
                  <start_tag>.json has to be under --out/results
  --light         MATH test is scored once per cycle, for the model the quiz chose, and the reading with the line is skipped.
                  The quiz chooses exactly as before; MATH test never decided anything.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def module(name, *args):
    return [sys.executable, "-m", f"dreamlite.{name}", *map(str, args)]


def stop_training(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main(argv=None, call=None, popen=None, nap=5):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dreams", required=True, help="jsonl of {problem} for cycle 1")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200, help="most training steps per cycle")
    ap.add_argument("--batch", type=int, default=32, help="problems per step")
    ap.add_argument("--every", type=int, default=8, help="steps between quizzes (8 steps = 256 problems)")
    ap.add_argument("--patience", type=int, default=1000, help="stop after this many problems without a better quiz")
    ap.add_argument("--micro_batch", type=int, default=4, help="answers per backward pass; 2 peaks at 14 GB, 8 needs over 38")
    ap.add_argument("--lr", default="2e-5")
    ap.add_argument("--base_tag", default="cycles_base", help="quiz result of the untrained model; made if missing")
    ap.add_argument("--real", action="store_true", help="train on real MATH-train questions, not dreams")
    ap.add_argument("--first_cycle", type=int, default=1)
    ap.add_argument("--start_tag", help="quiz tag of the model --first_cycle starts from")
    ap.add_argument("--start_adapter")
    ap.add_argument("--light", action="store_true", help="MATH test only for each cycle's chosen model")
    ap.add_argument("--deadline", type=float, default=float("inf"), help="unix time after which nothing new starts")
    ap.add_argument("--out", default="/workspace/runs/overnight")
    a = ap.parse_args(argv)
    assert bool(a.start_tag) == bool(a.start_adapter) == (a.first_cycle > 1), "--first_cycle above 1 needs --start_tag and --start_adapter, and the reverse"
    call = call or (lambda c: subprocess.run(c, check=True))
    popen = popen or subprocess.Popen
    O, me = Path(a.out), f"{a.name}_s{a.seed}"
    for d in ("results", "adapters", "nights", "outputs", "logs"):
        (O / d).mkdir(parents=True, exist_ok=True)

    def say(x):
        print(f"=== {time.strftime('%H:%M:%S', time.gmtime())} {me} {x}", flush=True)

    def result(tag, key):
        p = O / "results" / f"{tag}.json"
        return json.loads(p.read_text()).get(key) if p.exists() else None

    def quiz(tag, adapter, *more, mathtest=True):
        """Scores of one saved model. The results file is written once, at the end, so its last key marks a finished quiz."""
        if not result(tag, "mathtest" if mathtest else "quiz_greedy"):
            say(f"quiz {tag}" + ("" if mathtest else " (no MATH test)"))
            call(module("quiz", *(["--adapter", adapter] if adapter else []), "--tag", tag, *(["--mathtest"] if mathtest else []), *more, "--out", O))
        return {k: (result(tag, k) or {}).get("accuracy") for k in ("quiz", "quiz_greedy", "mathtest")}

    if a.start_tag:
        if not result(a.start_tag, "quiz"):
            raise RuntimeError(f"no quiz result for {a.start_tag} under {O / 'results'}")
        best = dict(tag=a.start_tag, adapter=a.start_adapter, **quiz(a.start_tag, a.start_adapter, mathtest=False))
        log = [dict(cycle=a.first_cycle - 1, problems=0, **best)]
    else:
        best = dict(tag=a.base_tag, adapter=None, **quiz(a.base_tag, None))
        log = [dict(cycle=0, problems=0, **best)]

    def record(**row):
        log.append(row)
        tmp = O / "results" / f"{me}.cycles.json.tmp"
        tmp.write_text(json.dumps(log, indent=2, default=str))
        os.replace(tmp, str(tmp)[:-4])
        print("CYCLE " + json.dumps(row, default=str), flush=True)

    for c in range(a.first_cycle, a.cycles + 1):
        if time.time() > a.deadline:
            say("deadline")
            break
        tag, seed, start = f"{me}_c{c}", 100 * a.seed + c, best
        init = ["--adapter", start["adapter"]] if start["adapter"] else []
        dreams = Path(a.dreams)
        if a.real:
            dreams = O / "nights" / f"{tag}.problems.jsonl"
            if not dreams.exists():
                from . import data
                train = data.math_train_dev()[0]                       # MATH train without the 500 quiz problems
                shown = data.math_prefix(train)                        # the 4 worked examples every prompt starts with
                rows = [r["problem"] for r in train if r["problem"] not in shown]
                assert len(train) - 4 <= len(rows) < len(train), (len(rows), len(train))
                say(f"real problems for {tag}: {len(rows)} MATH-train questions, no answers")
                tmp = Path(f"{dreams}.tmp")
                tmp.write_text("".join(json.dumps(dict(problem=q)) + "\n" for q in rows))
                os.replace(tmp, dreams)
        elif c > 1:
            dreams = O / "nights" / f"{tag}.problems.jsonl"
            if not result(tag, "imagine"):
                say(f"dream {tag} with {start['tag']}")
                call(module("imagine", "--tag", tag, "--seed", seed, "--n", a.steps * a.batch, "--stop_par", *init, "--out", O))
            used = result(tag, "imagine")["used"]
            if used < a.steps * a.batch / 2:          # training would go over the same few problems again and again
                raise RuntimeError(f"{start['tag']} invented only {used} usable problems")
        final = O / "adapters" / f"{tag}.pt"
        at = lambda k: final if k == a.steps else O / "adapters" / f"{tag}.step{k}.pt"
        ended = O / "results" / f"{tag}.ended.json"
        proc = None
        if not ended.exists() and not final.exists():
            say(f"train {tag} from {start['tag']}")
            proc = popen(module("opsd", "--ref", dreams, "--line_only", "--tag", tag, "--seed", seed, "--steps", a.steps,
                                "--batch", a.batch, "--save_every", a.every, "--clip", 0, "--lr", a.lr, "--max_grad_norm", "1.0",
                                "--gen_batch", 32, "--micro_batch", a.micro_batch, "--resume",
                                *(["--init", start["adapter"]] if start["adapter"] else []), "--out", O))
        why, best_k = "all steps done", 0
        try:
            for k in [*range(a.every, a.steps, a.every), a.steps]:
                while not at(k).exists() and proc and proc.poll() is None and time.time() < a.deadline:
                    time.sleep(nap)
                if not at(k).exists():
                    if proc and proc.poll() not in (None, 0):
                        raise RuntimeError(f"training {tag} failed with exit code {proc.returncode}")
                    why = json.loads(ended.read_text())["why"] if ended.exists() else "deadline"
                    break
                if time.time() > a.deadline and not result(f"{tag}_k{k}", "quiz_greedy" if a.light else "mathtest"):
                    why = "deadline"
                    break
                scores = quiz(f"{tag}_k{k}", at(k), mathtest=not a.light)
                better = scores["quiz"] > best["quiz"]
                if better:
                    best, best_k = dict(tag=f"{tag}_k{k}", adapter=at(k), **scores), k
                record(cycle=c, step=k, problems=k * a.batch, better=better, started_from=start["tag"], best=best["tag"], **scores)
                if (k - best_k) * a.batch >= a.patience:
                    why = f"no better quiz in {a.patience} problems"
                    break
        finally:
            if proc:
                stop_training(proc)
        if why != "deadline":
            ended.write_text(json.dumps(dict(why=why, best=best["tag"], kept=best_k > 0)))
        if a.light and best_k:                    # the chosen model's MATH test, in its own tag so the quiz that chose it stays as it was
            best["mathtest"] = quiz(f"{best['tag']}_test", best["adapter"])["mathtest"]
        record(cycle=c, ended=why, kept=best_k > 0, started_from=start["tag"], best=best["tag"],
               **{k: best[k] for k in ("quiz", "quiz_greedy", "mathtest")})
        if best_k and time.time() < a.deadline and not a.light:
            record(cycle=c, with_line=best["tag"], **quiz(f"{best['tag']}_line", best["adapter"], "--step_line", "next"))
    return log


if __name__ == "__main__":
    main()
