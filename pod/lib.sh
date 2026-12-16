# Helpers for pod jobs (RTX 4090, bf16). Sourced by every job in the queue.
# Everything goes under $O on the persistent volume. Adapters are scored beside the base (--adapter), never merged:
# a bfloat16 merge rounds away much of a small change. Queue jobs before 140, colab/ and run_*.sh need commit f0efaf7 or earlier.
set -euo pipefail
export HF_HOME=/workspace/hf
unset DREAMLITE_DTYPE DREAMLITE_GRAD_CKPT
PY=/root/venv/bin/python
O=/workspace/runs/overnight          # results/ adapters/ nights/ outputs/ logs/
REPO=/root/Dream-Lite
BASE=Qwen/Qwen3-1.7B-Base
B0=b0_pod                            # base model on this pod: reference for the answered/unanswered split
T=$($PY -c "import json;print(json.load(open('/workspace/runs/baselines/budget.json'))['tokens'])")   # 2,114,887
NIGHT1=/workspace/runs/dream/nights/dream_s0_n1.kept.jsonl
cd "$REPO"
mkdir -p $O/results $O/adapters $O/nights $O/outputs
COMMIT=$(git rev-parse --short HEAD)
# library versions decide numerics (answers.py also needs sympy's parse_latex(strict=)); log them with every job
echo "commit $COMMIT $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
$PY -c "from importlib.metadata import version as v; print(*(p + '=' + v(p) for p in ('vllm', 'torch', 'transformers', 'sympy', 'datasets', 'antlr4-python3-runtime')))"

has() { $PY -c "import json,sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$O/results/$1.json" "$2" 2>/dev/null; }
step() { echo "=== $(date -u +%H:%M:%S) $*"; }

# result <tag> [note]: one RESULT line (also appended to $O/pod_results.jsonl) with every score,
# the split by whether b0_pod answered each problem, and training facts.
result() {
  $PY - "$O" "$1" "${2:-}" "$COMMIT" <<'PYEOF'
import json, os, sys, time
O, tag, note, commit = sys.argv[1:5]
d, o = json.load(open(f"{O}/results/{tag}.json")), dict(tag=tag, note=note, commit=commit, time=time.strftime("%H:%M", time.gmtime()))
for k in ("dev", "gsmdev", "math500", "gsm8k", "mathtest", "mmlu"):
    if k in d:
        o[k] = d[k]["accuracy"]
for k in ("dev", "gsmdev", "math500", "gsm8k", "mathtest"):
    fb, ft = f"{O}/outputs/b0_pod.{k}.jsonl", f"{O}/outputs/{tag}.{k}.jsonl"
    if k in d and os.path.exists(fb) and os.path.exists(ft):
        b = [json.loads(l) for l in open(fb) if l.strip()]
        t = [json.loads(l) for l in open(ft) if l.strip()]
        if len(b) == len(t):
            ans = [i for i, x in enumerate(b) if x["pred"] is not None]
            un = [i for i, x in enumerate(b) if x["pred"] is None]
            o[k + "_split"] = dict(ans_correct=sum(t[i]["correct"] for i in ans), b0_ans_correct=sum(b[i]["correct"] for i in ans),
                                   ans_n=len(ans), unans_correct=sum(t[i]["correct"] for i in un), unans_n=len(un),
                                   no_answer=sum(x["pred"] is None for x in t))
if "train" in d:
    o["train"] = {k: d["train"].get(k) for k in ("data", "base", "seed", "examples", "epochs_done", "train_tokens", "steps", "lr", "rank", "loss_first", "loss_last", "seconds")}
for k in ("imagine", "rehearse"):
    if k in d:
        o[k] = {x: d[k].get(x) for x in ("prompts", "valid", "used", "dropped", "questions", "kept_questions", "kept_pairs", "unanimous", "no_majority", "hit_max_tokens", "total_seconds") if x in d[k]}
line = json.dumps(o)
open(f"{O}/pod_results.jsonl", "a").write(line + "\n")
print("RESULT " + line, flush=True)
PYEOF
}

# eval_model <tag> <adapter.pt|""> [sets]: the adapter beside BASE_MODEL (default base); "" scores the base itself.
#   default sets: dev,gsmdev (selection sets only)
eval_model() {
  local tag=$1 ad=$2 sets=${3:-dev,gsmdev} todo="" s
  for s in ${sets//,/ }; do has "$tag" "$s" || todo="$todo,$s"; done
  [ -z "$todo" ] || $PY -m dreamlite.evaluate --model "${BASE_MODEL:-$BASE}" ${ad:+--adapter "$ad"} --tag "$tag" --sets "${todo#,}" --out $O
}

# train_dev <tag> <pairs.jsonl> [train.py args...]
#   env: BASE_MODEL (default base), SETS (default dev,gsmdev), NOTE
train_dev() {
  local tag=$1 pairs=$2; shift 2
  local sets=${SETS:-dev,gsmdev}
  has "$tag" train || { step "train $tag"; $PY -m dreamlite.train --data "$pairs" --tag "$tag" --base "${BASE_MODEL:-$BASE}" --out $O "$@"; }
  step "eval $tag $sets"; eval_adapter "$tag" "$O/adapters/$tag.pt" "$sets"
}

# eval_adapter <tag> <adapter.pt> [sets]: score an existing adapter (env BASE_MODEL, NOTE)
eval_adapter() {
  eval_model "$1" "$2" "${3:-dev,gsmdev}"; result "$1" "${NOTE:-}"
}

# sweep <tag> <pairs.jsonl> <N|T> [train.py args...]: train N passes (or the fixed budget $T tokens when
# the third argument is T), saving every completed pass. The learning rate is constant after warmup, so
# pass k of a sweep is exactly a k-pass run with the same seed. Scores every saved pass (<tag>_ep<k>) and
# the final adapter (<tag>_fin) on dev,gsmdev. env BASE_MODEL, NOTE
sweep() {
  local tag=$1 pairs=$2 ep=$3; shift 3
  local base=${BASE_MODEL:-$BASE} lim
  if [ "$ep" = T ]; then lim="--budget_tokens $T"; else lim="--epochs $ep"; fi
  has "$tag" train || { step "train $tag ($ep)"; $PY -m dreamlite.train --data "$pairs" --tag "$tag" --base "$base" --out $O $lim --save_epochs "$@"; }
  for ad in $(ls $O/adapters/$tag.ep*.pt 2>/dev/null | sort -V) $O/adapters/$tag.pt; do
    local k=${ad##*/$tag.}; k=${k%.pt}
    if [ "$ad" = "$O/adapters/$tag.pt" ]; then [ "$ep" = T ] || continue; k=fin; fi
    [ -e $O/results/${tag}_$k.json ] || cp $O/results/$tag.json $O/results/${tag}_$k.json
    step "eval ${tag}_$k"; NOTE="${NOTE:-} [$k of $ep]" eval_adapter "${tag}_$k" "$ad"
  done
}

# filt <samples> <out> [refilter args]: refilter + curate (cut after the answer, drop dups and texts whose boxes disagree)
filt() {
  local s=$1 out=$2; shift 2
  $PY -m dreamlite.refilter "$s" "${out%.jsonl}.raw.jsonl" "$@"
  $PY -m dreamlite.curate "${out%.jsonl}.raw.jsonl" "$out" --per_problem 2
}
