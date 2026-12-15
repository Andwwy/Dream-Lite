# Helpers for Colab jobs. Sourced by every job in colab/queue/.
# Everything a job writes goes under $R on the Colab disk; nothing here uses gold answers for training.
set -euo pipefail
export HF_HOME=/content/hf
export DREAMLITE_DTYPE=${DREAMLITE_DTYPE:-float16}     # a T4 has no bfloat16
export DREAMLITE_GRAD_CKPT=${DREAMLITE_GRAD_CKPT:-1}   # training at batch_tokens=3000 does not fit a T4 otherwise
PY=/content/venv/bin/python
R=/content/runs                                        # results/, adapters/, nights/, outputs/, logs/
M=/content/merged
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASE=Qwen/Qwen3-1.7B-Base
NIGHT1=$REPO/results/dream/nights/dream_s0_n1.kept.jsonl   # night 1, seed 0 (made on the RTX 4090)
cd "$REPO"
mkdir -p $R/results $R/adapters $R/logs $M

has() { $PY -c "import json,sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$R/results/$1.json" "$2" 2>/dev/null; }

# result <tag>: one RESULT line with every score and the training facts for that tag
result() {
  $PY - "$R/results/$1.json" "$1" <<'PYEOF'
import json, sys
d, o = json.load(open(sys.argv[1])), dict(tag=sys.argv[2])
for k in ("dev", "gsmdev", "math500", "gsm8k", "mathtest", "mmlu"):
    if k in d:
        o[k] = d[k]["accuracy"]
        if "mean_output_tokens" in d[k]:
            o[k + "_len"] = d[k]["mean_output_tokens"]
# Split each selection/test set by whether b0_t4 gave an answer there (analysis.md section 0):
# gains on the b0-unanswered problems are mostly "learned to finish with a box", not better reasoning.
import os
R = os.path.dirname(os.path.dirname(sys.argv[1]))
for k in ("dev", "gsmdev", "math500", "gsm8k", "mathtest"):
    fb, ft = f"{R}/outputs/b0_t4.{k}.jsonl", f"{R}/outputs/{sys.argv[2]}.{k}.jsonl"
    if k in d and os.path.exists(fb) and os.path.exists(ft):
        b = [json.loads(l) for l in open(fb) if l.strip()]
        t = [json.loads(l) for l in open(ft) if l.strip()]
        if len(b) == len(t):
            ans = [i for i, x in enumerate(b) if x["pred"] is not None]
            un = [i for i, x in enumerate(b) if x["pred"] is None]
            o[k + "_split"] = dict(ans_correct=sum(t[i]["correct"] for i in ans), ans_n=len(ans),
                                   unans_correct=sum(t[i]["correct"] for i in un), unans_n=len(un),
                                   no_answer=sum(x["pred"] is None for x in t))
if "train" in d:
    o["train"] = {k: d["train"].get(k) for k in ("examples", "epochs_done", "steps", "lr", "rank", "loss_first", "loss_last", "seconds")}
for k in ("imagine", "rehearse"):
    if k in d:
        o[k] = {x: d[k].get(x) for x in ("prompts", "valid", "used", "questions", "kept_questions", "kept_pairs", "unanimous", "no_majority", "hit_max_tokens", "output_tokens_per_s", "total_seconds") if x in d[k]}
print("RESULT " + json.dumps(o))
PYEOF
}

# eval_model <tag> <model name or dir> [sets]   sets default: dev,gsmdev (selection sets, not test sets)
eval_model() {
  local tag=$1 model=$2 sets=${3:-dev,gsmdev} todo=""
  for s in ${sets//,/ }; do has "$tag" "$s" || todo="$todo,$s"; done
  [ -z "$todo" ] || $PY -m dreamlite.evaluate --model "$model" --tag "$tag" --sets "${todo#,}" --out $R
  result "$tag"
}

# train_dev <tag> <pairs.jsonl> [train.py args...]
#   env: BASE_MODEL (model to train on, default the base model), SETS (default dev,gsmdev),
#        KEEP_MERGED=1 keeps the merged model in $M/<tag> (needed to start a later night from it)
train_dev() {
  local tag=$1 pairs=$2; shift 2
  local base=${BASE_MODEL:-$BASE} sets=${SETS:-dev,gsmdev} need=0
  has "$tag" train || $PY -m dreamlite.train --data "$pairs" --tag "$tag" --base "$base" --out $R "$@"
  for s in ${sets//,/ }; do has "$tag" "$s" || need=1; done
  if [ $need = 1 ] || [ -n "${KEEP_MERGED:-}" ]; then
    [ -d "$M/$tag" ] || $PY -m dreamlite.merge --adapter "$R/adapters/$tag.pt" --base "$base" --out "$M/$tag"
  fi
  eval_model "$tag" "$M/$tag" "$sets"
  [ -n "${KEEP_MERGED:-}" ] || rm -rf "$M/$tag"
}

# rr1_samples: saved seed-1 rehearsal samples of the 1,671 night-1 problems with >= 3/8 agreement
# (rebuilt if a recycled VM lost them; about the cost of 006).
rr1_samples() {
  [ -s $R/nights/rr1.samples.jsonl ] || $PY -m dreamlite.rehearse --tag rr1 --seed 1 \
      --questions overnight/data/n1_agree3plus.jsonl --subdir nights --out $R --save_samples
  echo $R/nights/rr1.samples.jsonl
}

# rr1_data vote|fmt: the two arms of the vote-vs-format comparison, built from the rr1 samples if missing.
#   vote: agreement 5-7 of 8, first 2 majority solutions; fmt: votes ignored, 594 random problems,
#   2 random answered samples each. Both cleaned with curate --first_match. Prints the path.
rr1_data() {
  local S; S=$(rr1_samples | tail -n 1)
  if [ "$1" = vote ]; then
    [ -s $R/nights/rr1_57fm.jsonl ] || { $PY -m dreamlite.refilter $S $R/nights/rr1_57.raw.jsonl --lo 5 --hi 7 --per_problem 2 >&2
      $PY -m dreamlite.curate $R/nights/rr1_57.raw.jsonl $R/nights/rr1_57fm.jsonl --first_match >&2; }
    echo $R/nights/rr1_57fm.jsonl
  else
    [ -s $R/nights/rr1_fmt.jsonl ] || { $PY -m dreamlite.refilter $S $R/nights/rr1_fmt.raw.jsonl --lo 0 --hi 8 --any_sample --max_problems 594 --per_problem 2 >&2
      $PY -m dreamlite.curate $R/nights/rr1_fmt.raw.jsonl $R/nights/rr1_fmt.jsonl --first_match >&2; }
    echo $R/nights/rr1_fmt.jsonl
  fi
}

# opsd_dev <tag> <ref> [opsd.py args...]: on-policy self-distillation (dreamlite/opsd.py), then
# evaluate saved checkpoints (<tag>_step<N>) on STEP_SETS and the final adapter (<tag>) on SETS.
#   ref: gold (MATH train gold solutions) or a jsonl of {problem, solution} (e.g. vote-winning dreams)
#   env: EVAL_STEPS (space-separated steps to evaluate, default every checkpoint),
#        SETS (final adapter, default dev,gsmdev), STEP_SETS (checkpoints, default $SETS)
# Training runs with --resume: if the runtime is lost, rerunning the job continues from the last save.
opsd_dev() {
  local tag=$1 ref=$2; shift 2
  local sets=${SETS:-dev,gsmdev} a t n s
  local step_sets=${STEP_SETS:-$sets}
  has "$tag" train || $PY -m dreamlite.opsd --ref "$ref" --tag "$tag" --out $R --resume "$@"
  for a in $(ls $R/adapters/$tag.step*.pt 2>/dev/null | sort -V) $R/adapters/$tag.pt; do
    [ -e "$a" ] || continue
    t=$(basename "$a" .pt); t=${t/.step/_step}; n=${t##*_step}
    if [ "$t" = "$tag" ]; then s=$sets; else
      [ -z "${EVAL_STEPS:-}" ] || [[ " $EVAL_STEPS " == *" $n "* ]] || continue
      s=$step_sets
    fi
    [ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$a" --out "$M/$t"
    eval_model "$t" "$M/$t" "$s"
    rm -rf "$M/$t"
  done
}

# mcnemar <tag> <base tag> <set>: paired exact McNemar test on per-problem correctness, one RESULT line.
mcnemar() {
  $PY - "$R/outputs/$2.$3.jsonl" "$R/outputs/$1.$3.jsonl" "$1" "$2" "$3" <<'PYEOF'
import json, sys
from math import comb
b, t = ([json.loads(l) for l in open(f) if l.strip()] for f in sys.argv[1:3])
won = sum(y["correct"] and not x["correct"] for x, y in zip(b, t))
lost = sum(x["correct"] and not y["correct"] for x, y in zip(b, t))
n = won + lost
p = min(1.0, 2 * sum(comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1.0
print("RESULT " + json.dumps(dict(tag=f"mcnemar_{sys.argv[5]}_{sys.argv[3]}_vs_{sys.argv[4]}", won=won, lost=lost, p_exact=round(p, 4))))
PYEOF
}
