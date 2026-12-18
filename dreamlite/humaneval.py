"""HumanEval (164 Python problems), pass@1 with one greedy completion, as a small coding test.

  python -m dreamlite.humaneval [--adapter ADAPTER.pt] --tag TAG --out DIR

The prompt is the standard one (signature and docstring), with no examples. Two variants per model:
  plain: the prompt as it is.
  steps: the prompt followed by STEP_COMMENT, one comment line at the indentation of the function body.
The completion is kept up to the end of the function: the first line that starts at the left margin ends it, so blank lines and
comments inside the body stay. Scored with the official unit tests, every problem in its own Python process with a 10 s limit.
Before any model is loaded, the 164 reference solutions go through the same scoring and all have to pass.
"""
import argparse
import ast
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STEP_COMMENT = "    # Let's think step by step in comments, then write the code.\n"
VARIANTS = {"plain": "", "steps": STEP_COMMENT}
STOP = ["\ndef ", "\nclass ", "\nif __name__", "\nprint("]      # vLLM takes at most 4; cut_function does the rest
TIMEOUT = 10
# The safety switches of the official harness (human-eval, execution.py, reliability_guard): the tested code cannot delete or
# move files, start programs or use more than 4 GB.
GUARD = '''import builtins, os, shutil, subprocess, sys
try:
    import resource
    for _k in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
        resource.setrlimit(_k, (4 << 30, 4 << 30))
except Exception:
    pass
for _n in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "setuid", "fork", "forkpty", "killpg", "rename", "renames",
           "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot", "lchmod", "lchown"):
    if hasattr(os, _n):
        setattr(os, _n, None)
shutil.rmtree = shutil.move = shutil.chown = subprocess.Popen = None
builtins.exit = builtins.quit = None
'''


def problems():
    from datasets import load_dataset
    rows = list(load_dataset("openai/openai_humaneval", split="test"))
    assert len(rows) == 164, len(rows)
    return rows


def cut_function(completion):
    """The completion up to the end of the function body: everything before the first line that starts at the left margin."""
    kept = []
    for line in completion.split("\n"):
        if line and not line[0].isspace():
            break
        kept.append(line)
    return "\n".join(kept)


def parses(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def run_tests(problem, body, extra=""):
    """(passed, short reason). `body` continues problem['prompt'] + extra."""
    program = (GUARD + "\n" + problem["prompt"] + extra + body + "\n\n" + problem["test"] + "\n\n" + f"check({problem['entry_point']})\n")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "solution.py"
        path.write_text(program)
        try:
            r = subprocess.run([sys.executable, "-I", str(path)], cwd=d, capture_output=True, text=True, timeout=TIMEOUT,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return (True, "passed") if r.returncode == 0 else (False, (r.stderr.strip().splitlines() or ["no message"])[-1][:200])


def score(problem, completion, variant):
    extra, body = VARIANTS[variant], cut_function(completion)
    passed, why = run_tests(problem, body, extra)
    return dict(task_id=problem["task_id"], variant=variant, passed=passed, why=why, parse_ok=parses(problem["prompt"] + extra + body),
                completion=completion, body=body)


def score_all(jobs, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: score(*j), jobs))


def summary(recs):
    out = {}
    for v in VARIANTS:
        part = [r for r in recs if r["variant"] == v]
        out[v] = dict(pass1=round(100 * sum(r["passed"] for r in part) / len(part), 2), n=len(part),
                      parse_fail=sum(not r["parse_ok"] for r in part), timeout=sum(r["why"] == "timeout" for r in part),
                      hit_limit=sum(r.get("finish") == "length" for r in part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = problems()
    canon = [run_tests(r, r["canonical_solution"])[0] for r in rows]
    print(f"CANON {sum(canon)}/{len(canon)} reference solutions pass", flush=True)
    assert all(canon), [r["task_id"] for r, ok in zip(rows, canon) if not ok]
    from .infer import BASE, generate, load_llm, update_json
    llm = load_llm(BASE, adapter=a.adapter)
    jobs, finish = [], []
    for v, extra in VARIANTS.items():
        outs, _ = generate(llm, [r["prompt"] + extra for r in rows], with_finish=True, max_tokens=a.max_tokens, stop=STOP, temperature=0.0)
        for r, ((text, f),) in zip(rows, outs):
            jobs.append((r, text, v))
            finish.append(f)
    recs = [dict(r, finish=f) for r, f in zip(score_all(jobs), finish)]
    (Path(a.out) / "outputs").mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "outputs" / f"{a.tag}.humaneval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    res = summary(recs)
    update_json(Path(a.out) / "results" / f"{a.tag}.json", humaneval=res)
    print(f"CODE {a.tag} {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
