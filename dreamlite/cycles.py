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
    ap.add_argument("--deadline", type=float, default=float("inf"), help="unix time after which nothing new starts")
    ap.add_argument("--out", default="/workspace/runs/overnight")
    a = ap.parse_args(argv)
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

    def quiz(tag, adapter, *more):
        """Scores of one saved model. mathtest is written last, so it marks a finished quiz."""
        if not result(tag, "mathtest"):
            say(f"quiz {tag}")
            call(module("quiz", *(["--adapter", adapter] if adapter else []), "--tag", tag, "--mathtest", *more, "--out", O))
        return {k: result(tag, k)["accuracy"] for k in ("quiz", "quiz_greedy", "mathtest")}

    best = dict(tag=a.base_tag, adapter=None, **quiz(a.base_tag, None))
    log = [dict(cycle=0, problems=0, **best)]

    def record(**row):
        log.append(row)
        tmp = O / "results" / f"{me}.cycles.json.tmp"
        tmp.write_text(json.dumps(log, indent=2, default=str))
        os.replace(tmp, str(tmp)[:-4])
        print("CYCLE " + json.dumps(row, default=str), flush=True)

    for c in range(1, a.cycles + 1):
        if time.time() > a.deadline:
            say("deadline")
            break
        tag, seed, start = f"{me}_c{c}", 100 * a.seed + c, best
        init = ["--adapter", start["adapter"]] if start["adapter"] else []
        dreams = Path(a.dreams)
        if c > 1:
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
                if time.time() > a.deadline and not result(f"{tag}_k{k}", "mathtest"):
                    why = "deadline"
                    break
                scores = quiz(f"{tag}_k{k}", at(k))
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
        record(cycle=c, ended=why, kept=best_k > 0, started_from=start["tag"], best=best["tag"],
               **{k: best[k] for k in ("quiz", "quiz_greedy", "mathtest")})
        if best_k and time.time() < a.deadline:
            record(cycle=c, with_line=best["tag"], **quiz(f"{best['tag']}_line", best["adapter"], "--step_line", "next"))
    return log


if __name__ == "__main__":
    main()
