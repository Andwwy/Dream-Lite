"""Dry runs of pod/lib.sh and pod/queue/140_opsd2.sh with a stub python that records every command (no GPU, no pod).

  python tests/test_job.py          (prints the exact command sequence of job 140)
"""
import contextlib, io, json, os, re, subprocess, sys, tempfile, torch
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from dreamlite import check_serving

STUB = r'''#!SYS
"""Stub for /root/venv/bin/python: logs the call; -c and - run for real; modules write the results they would."""
import json, os, subprocess, sys
from pathlib import Path
a, env = sys.argv[1:], os.environ
log = " ".join(a).replace(env["WS"], "/workspace").replace(env["REPO"], "/root/Dream-Lite")
if a[0] == "-c" and "importlib.metadata" in a[1]:
    print("vllm=0.34.0 torch=2.14.0 transformers=5.22.2 sympy=1.14.0 datasets=x antlr4-python3-runtime=4.11.1"); sys.exit()
if a[0] in ("-c", "-"):
    sys.exit(subprocess.run([sys.executable] + a).returncode)
with open(env["CALLS"], "a") as f:
    f.write(("DREAMLITE_GRAD_CKPT=1 " if env.get("DREAMLITE_GRAD_CKPT") else "") + log + "\n")
if a[0] != "-m":
    sys.exit()
arg = lambda k, d=None: a[a.index(k) + 1] if k in a else d
mod, tag, out = a[1], arg("--tag"), arg("--out")
if mod == "dreamlite.check_serving":
    print(open(env["SERVING"]).read(), end=""); sys.exit()
if mod == "dreamlite.opsd" and tag == env.get("OOM") and arg("--gen_batch") == "32":
    sys.exit("CUDA out of memory")
res = Path(out) / "results" / f"{tag}.json"
d = json.loads(res.read_text()) if res.exists() else {}
if mod in ("dreamlite.train", "dreamlite.opsd"):
    d["train"] = {}
    for p in [f"{tag}.pt"] + [f"{tag}.ep{k}.pt" for k in (1, 2) if "--save_epochs" in a]:
        (Path(out) / "adapters" / p).write_text("")
elif mod == "dreamlite.evaluate":
    d.update({s: dict(accuracy=1.0) for s in arg("--sets").split(",")})
elif mod == "dreamlite.quiz":
    d.update(quiz=dict(accuracy=1.0), mathtest=dict(accuracy=1.0))
else:
    sys.exit(f"stub: unknown module {mod}")
res.write_text(json.dumps(d))
'''


def serving_report(vllm_err):
    """check_serving's own report lines for fake log-probs: the base is 0.5 away from training, vLLM vllm_err."""
    g = torch.Generator().manual_seed(0)
    ref = [torch.log_softmax(torch.randn(50, generator=g), -1) for _ in range(4)]
    near = lambda e: [{t: x[t].item() + e for t in x.topk(20).indices.tolist()} for x in ref]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for name, e in (("vllm vs train", vllm_err), ("merged vs train", 0.3), ("base vs train", 0.5), ("vllm0 vs base", 0.01)):
            check_serving.report(name, ref, near(e))
    return buf.getvalue()


def sandbox(script, serving_err=0.01, oom=None):
    """Run `script` (bash source, may source /root/Dream-Lite/pod/lib.sh) with the pod paths moved into a temp dir.
    Returns (exit code, recorded python calls, output)."""
    t = Path(tempfile.mkdtemp())
    ws, repo, bin_ = t / "workspace", t / "repo", t / "bin"
    for d in (ws / "runs/baselines", ws / "runs/overnight/nights", repo / "pod", bin_):
        d.mkdir(parents=True)
    (ws / "runs/baselines/budget.json").write_text('{"tokens": 2114887}')
    for arm in ("voted", "outvoted", "other"):
        (ws / f"runs/overnight/nights/teach6.{arm}.jsonl").write_text('{"problem": "p", "solution": "s"}\n')
    (t / "serving.txt").write_text(serving_report(serving_err))
    fix = lambda s: s.replace("/root/venv/bin/python", str(bin_ / "python")).replace("/workspace", str(ws)) \
                     .replace("/root/Dream-Lite", str(repo))
    (repo / "pod/lib.sh").write_text(fix((R / "pod/lib.sh").read_text()))
    (bin_ / "python").write_text(STUB.replace("SYS", sys.executable))
    (bin_ / "git").write_text("#!/bin/sh\necho f0f0f0f\n")
    (bin_ / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA GeForce RTX 4090, 570.00'\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", WS=str(ws), REPO=str(repo), CALLS=str(t / "calls"),
               SERVING=str(t / "serving.txt"), OOM=oom or "")
    p = subprocess.run(["bash", "-c", fix(script)], env=env, capture_output=True, text=True)
    calls = (t / "calls").read_text().splitlines() if (t / "calls").exists() else []
    return p.returncode, calls, p.stdout + p.stderr


# 1. lib.sh helpers score adapters beside the base with --adapter; nothing is merged
code, calls, out = sandbox("""source /root/Dream-Lite/pod/lib.sh
train_dev t1 /x/pairs.jsonl --seed 0
eval_adapter e1 /x/a.pt math500
BASE_MODEL=/x/other eval_model m1 "" dev
sweep sw /x/pairs.jsonl 2""")
assert code == 0, out
assert not any("merge" in c for c in calls) and "/root/merged" not in out, calls
want = ["-m dreamlite.train --data /x/pairs.jsonl --tag t1 --base Qwen/Qwen3-1.7B-Base --out /workspace/runs/overnight --seed 0",
        "-m dreamlite.evaluate --model Qwen/Qwen3-1.7B-Base --adapter /workspace/runs/overnight/adapters/t1.pt --tag t1 --sets dev,gsmdev --out /workspace/runs/overnight",
        "-m dreamlite.evaluate --model Qwen/Qwen3-1.7B-Base --adapter /x/a.pt --tag e1 --sets math500 --out /workspace/runs/overnight",
        "-m dreamlite.evaluate --model /x/other --tag m1 --sets dev --out /workspace/runs/overnight",
        "-m dreamlite.train --data /x/pairs.jsonl --tag sw --base Qwen/Qwen3-1.7B-Base --out /workspace/runs/overnight --epochs 2 --save_epochs",
        "-m dreamlite.evaluate --model Qwen/Qwen3-1.7B-Base --adapter /workspace/runs/overnight/adapters/sw.ep1.pt --tag sw_ep1 --sets dev,gsmdev --out /workspace/runs/overnight",
        "-m dreamlite.evaluate --model Qwen/Qwen3-1.7B-Base --adapter /workspace/runs/overnight/adapters/sw.ep2.pt --tag sw_ep2 --sets dev,gsmdev --out /workspace/runs/overnight"]
assert calls == want, "\n".join(calls)
assert re.search(r"vllm=0.34.0 .*sympy=1.14.0", out) and out.count("RESULT ") == 4, out
print("ok 1: train_dev, eval_adapter, eval_model and sweep pass --adapter; no merge; versions logged")

# 2. job 140: the exact command sequence
job = (R / "pod/queue/140_opsd2.sh").read_text()
code, calls, out = sandbox(job)
assert code == 0, out
print("   job 140 dry run:\n" + "\n".join("     $PY " + c for c in calls))
O = "/workspace/runs/overnight"
quiz = lambda tag, ad="": f"-m dreamlite.quiz {ad}--tag {tag} --mathtest --out {O}"
train = lambda arm, s: (f"-m dreamlite.opsd --ref {O}/nights/teach6.{arm}.jsonl --tag opsd2_{arm}_s{s} --seed {s} --steps 10 "
                        f"--save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out {O} --gen_batch 32 --micro_batch 2")
arm = lambda a, s: [train(a, s), quiz(f"opsd2_{a}_s{s}", f"--adapter {O}/adapters/opsd2_{a}_s{s}.pt ")]
want = (["tests/test_answers.py", "tests/test_opsd.py", f"-m dreamlite.check_serving --adapter {O}/adapters/opsd_voted_s0.pt",
         quiz("c2_base")]
        + [c for s, order in ((0, "voted outvoted other"), (1, "outvoted other voted"), (2, "other voted outvoted"))
           for a in order.split() for c in arm(a, s)]
        + [quiz("c2_base_b")])
assert calls == want, "\n".join(calls)
done = re.findall(r"=== \S+ done (\S+)", out)
assert all({f"opsd2_{a}_s{s}" for a in ("voted", "outvoted", "other")} <= set(done[:1 + 3 * (s + 1)]) for s in range(3)), done
assert "serving check: vllm vs train" in out, out
print("ok 2: job 140 runs CPU tests, the serving check, the base, 3 arms per seed (rotated), the base again")

# 3. the job stops before any training when vLLM with the adapter is not clearly closer to training than the base
code, calls, out = sandbox(job, serving_err=0.3)
assert code != 0 and not any("dreamlite.opsd" in c or "dreamlite.quiz" in c for c in calls), (code, calls)
code, calls, out = sandbox(job, serving_err=0.2)
assert code == 0, out
print("ok 3: serving check stops the job at 0.3 vs 0.5 (base), passes at 0.2")

# 4. an out-of-memory first attempt is retried with gradient checkpointing and smaller batches
code, calls, out = sandbox(job, oom="opsd2_other_s1")
retry = [c for c in calls if c.startswith("DREAMLITE_GRAD_CKPT=1")]
assert code == 0 and len(retry) == 1 and "--tag opsd2_other_s1" in retry[0] and "--gen_batch 16 --micro_batch 1" in retry[0], calls
print("ok 4: out-of-memory retry")
