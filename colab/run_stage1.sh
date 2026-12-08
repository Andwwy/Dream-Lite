#!/usr/bin/env bash
# Stage 1 (NEXT.md): test whether matching the 4-shot eval prompt during training fixes
# (1) own-greedy null control (should become harmless) and (2) gold MATH LoRA B2 (should beat B0).
#
# Resume-safe: stores all results, adapters, and per-example outputs on Google Drive ($OUT).
# If Colab disconnects, reconnect and re-run this script; completed runs are skipped automatically.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"

PY=${PY:-/content/venv/bin/python}
[ -x "$PY" ] || PY=$(command -v python3)
OUT=${OUT:-/content/drive/MyDrive/dream-lite/stage1}
MERGED=${MERGED:-/content/merged}
BASE=${BASE:-Qwen/Qwen3-1.7B-Base}
NULL_DATA="$REPO/results/overnight_pod/nights/big.null.jsonl"

export HF_HOME=${HF_HOME:-/content/hf}
mkdir -p "$OUT/results" "$OUT/adapters" "$OUT/outputs" "$MERGED" "$HF_HOME"

# Detect GPU and set dtype / gradient checkpointing automatically
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n 1)
GPU_NAME=$(echo "$GPU_INFO" | cut -d',' -f1 | xargs)
GPU_MEM_MB=$(echo "$GPU_INFO" | cut -d',' -f2 | xargs)
echo "=== GPU: $GPU_NAME (${GPU_MEM_MB} MB) | OUT: $OUT ==="

if echo "$GPU_NAME" | grep -qi "T4"; then
  echo "WARNING: T4 detected (fp16 only, ~15x slower). Strongly prefer A100 or L4 in Colab Pro!"
  export DREAMLITE_DTYPE=float16
  export DREAMLITE_GRAD_CKPT=1
else
  export DREAMLITE_DTYPE=bfloat16
  if [ "$GPU_MEM_MB" -lt 35000 ]; then
    export DREAMLITE_GRAD_CKPT=1
    echo "=== VRAM < 35GB: enabling DREAMLITE_GRAD_CKPT=1 for safety ==="
  fi
fi

has() {
  "$PY" -c "import json,sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" \
    "$OUT/results/$1.json" "$2" 2>/dev/null
}

eval_model() {
  local tag=$1 model=$2 sets=${3:-dev,gsmdev} todo="" s
  for s in ${sets//,/ }; do has "$tag" "$s" || todo="$todo,$s"; done
  [ -z "$todo" ] || "$PY" -m dreamlite.evaluate --model "$model" --tag "$tag" --sets "${todo#,}" --out "$OUT"
}

run_one() {
  local tag=$1 data_arg=$2 sol_budget=$3 seed=$4
  if has "$tag" dev && has "$tag" gsmdev; then
    echo "=== [SKIP] $tag already complete ==="
    return 0
  fi
  echo "=== $(date -u +%H:%M:%S) START $tag (data=$data_arg sol_tokens=$sol_budget seed=$seed) ==="
  has "$tag" train || "$PY" -m dreamlite.train \
    --data "$data_arg" \
    --tag "$tag" \
    --seed "$seed" \
    --matched_prompt \
    --budget_sol_tokens "$sol_budget" \
    --batch_tokens 4000 \
    --grad_accum 4 \
    --lr 1e-4 \
    --warmup 30 \
    --rank 16 \
    --out "$OUT"

  [ -d "$MERGED/$tag" ] || "$PY" -m dreamlite.merge \
    --adapter "$OUT/adapters/$tag.pt" \
    --base "$BASE" \
    --out "$MERGED/$tag"

  eval_model "$tag" "$MERGED/$tag" "dev,gsmdev"
  rm -rf "$MERGED/$tag"
  "$PY" "$REPO/colab/summarize_stage1.py" "$OUT"
}

# 0. Same-stack B0 anchor (must run first so answered/unanswered splits compare against b0_colab)
echo "=== $(date -u +%H:%M:%S) Anchor: b0_colab ==="
eval_model "b0_colab" "$BASE" "dev,gsmdev"

# 1. Seed 0 quick smoke across all 4 arms first (gives early signal in ~20-30 min!)
run_one "mp_null_80k_s0"  "$NULL_DATA" 80000  0
run_one "mp_gold_80k_s0"  "gold"       80000  0
run_one "mp_null_550k_s0" "$NULL_DATA" 550000 0
run_one "mp_gold_550k_s0" "gold"       550000 0

# 2. Seeds 1 and 2 for statistical reliability
for s in 1 2; do
  run_one "mp_null_80k_s${s}"  "$NULL_DATA" 80000  "$s"
  run_one "mp_gold_80k_s${s}"  "gold"       80000  "$s"
  run_one "mp_null_550k_s${s}" "$NULL_DATA" 550000 "$s"
  run_one "mp_gold_550k_s${s}" "gold"       550000 "$s"
done

echo "=== $(date -u +%H:%M:%S) STAGE 1 COMPLETE ==="
"$PY" "$REPO/colab/summarize_stage1.py" "$OUT"
