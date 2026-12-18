#!/usr/bin/env bash
# One Google Cloud Run task (1 RTX PRO 6000): dream cycles of step-by-step training. Image python:3.12, bucket mounted at /bucket.
#   bash -c "tar xzf /bucket/code.tgz -C /root && bash /root/Dream-Lite/pod/gcp_job.sh"
# env: MODE trial|full|long|code   STOP_AT unix time when everything ends   SEED0 seed of task 0 (task i runs SEED0 + i)
#      NAME CYCLES STEPS PATIENCE (full): the control is NAME=long CYCLES=1 PATIENCE=1000000, one long cycle with the first teacher
# Results, saved models and logs go to /bucket/runs. A task that is started again continues where it was.
set -euo pipefail
: "${MODE:?}" "${STOP_AT:?}"
SEED=$(( ${SEED0:-0} + ${CLOUD_RUN_TASK_INDEX:-0} ))
O=/bucket/runs; mkdir -p $O/logs
LOG=$O/logs/${MODE}_s${SEED}_$(date -u +%H%M%S).log
exec > >(tee "$LOG") 2>&1
left() { echo $(( STOP_AT - $(date +%s) )); }
[ "$(left)" -gt 300 ] || { echo "past STOP_AT"; exit 0; }
echo "$MODE seed $SEED, $(( $(left) / 60 )) min left"; nvidia-smi
cd /root/Dream-Lite; cat CODE_VERSION
pip install -q uv
uv pip install -q --system vllm==0.34.0 torch==2.14.0 transformers==5.22.2 sympy==1.14.0 antlr4-python3-runtime==4.11.1 datasets
python -c "from importlib.metadata import version as v; print(*(p + '=' + v(p) for p in ('vllm','torch','transformers','sympy','datasets','antlr4-python3-runtime')))"
export HF_HOME=/root/hf DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Hugging Face refuses some requests when many are sent: fetch the model and data once, then every process reads the local copy.
for i in $(seq 20); do
  python -c "
from huggingface_hub import snapshot_download
from dreamlite import data
from dreamlite.train import BASE
print('model at', snapshot_download(BASE))
print('problems', *(len(x) for x in (*data.math_train_dev(), data.math_test(), data.gsm8k('test'))))
if '$MODE' == 'long': print('more', len(data.gsm8k('train')), len(data.mmlu_subset()))
if '$MODE' == 'code':
    from dreamlite import humaneval
    print('humaneval', len(humaneval.problems()))" && break
  [ "$i" -lt 20 ] || { echo "download failed"; exit 1; }
  sleep 30
done
export HF_HUB_OFFLINE=1
# The quiz runs beside the training on the same 96 GB card. Each gets a fixed part: training 38 GB; quiz 30 GB of cache plus the model.
export DREAMLITE_TRAIN_FRAC=0.40 DREAMLITE_KV_GB=30 DREAMLITE_GPU_FRAC=0.40
D=$PWD/results/overnight_pod/nights/all_dreams.jsonl
if [ "$MODE" = trial ]; then            # every step the full run takes, as small as possible, and the two untrained scores
  T=/bucket/trial_${STOP_AT}_s$SEED; M="--line_only --clip 0 --lr 2e-5 --max_grad_norm 1.0 --gen_batch 32 --micro_batch 4 --resume --out $T"
  run() { echo "=== $(date -u +%H:%M:%S) $*"; timeout -k 60 "$(left)" python -m "$@"; }
  [ -e $O/results/cycles_base.json ] || run dreamlite.quiz --tag cycles_base --mathtest --out $O
  [ -e $O/results/cycles_prompt.json ] || run dreamlite.quiz --tag cycles_prompt --step_line next --mathtest --out $O
  run dreamlite.opsd --ref $D --tag t1 --steps 10 --save_every 2 $M &      # long enough to train through a whole quiz
  tp=$!
  while [ ! -e $T/adapters/t1.step2.pt ] && kill -0 $tp; do sleep 3; done
  run dreamlite.quiz --adapter $T/adapters/t1.step2.pt --tag t1_k2 --mathtest --out $T
  wait $tp
  run dreamlite.imagine --tag t2 --seed 1 --n 64 --stop_par --adapter $T/adapters/t1.pt --out $T
  run dreamlite.opsd --ref $T/nights/t2.problems.jsonl --tag t2 --steps 2 --save_every 2 $M --init $T/adapters/t1.pt
  echo "=== TRIAL OK"
elif [ "$MODE" = long ]; then           # one long greedy answer per MATH test and GSM8K test problem, then MMLU; ITEMS = "tag[:adapter] ...", every 3rd per task
  unset DREAMLITE_KV_GB; export DREAMLITE_GPU_FRAC=0.90 DREAMLITE_MAX_LEN=10240
  n=0
  for it in $ITEMS; do
    if [ $(( n % ${CLOUD_RUN_TASK_COUNT:-1} )) = "${CLOUD_RUN_TASK_INDEX:-0}" ] && [ ! -e $O/long/outputs/${it%%:*}.long.jsonl ]; then
      ad=""; [ "$it" = "${it%%:*}" ] || ad="--adapter $O/adapters/${it#*:}"
      echo "=== $(date -u +%H:%M:%S) long ${it%%:*}"; timeout -k 60 "$(left)" python -m dreamlite.longeval --tag "${it%%:*}" $ad --out $O/long
      timeout -k 60 "$(left)" python -m dreamlite.mmlu --tag "${it%%:*}" $ad --out $O/long || echo "mmlu failed for ${it%%:*}"
    fi
    n=$(( n + 1 ))
  done
  echo "=== LONG OK"
elif [ "$MODE" = code ]; then           # HumanEval, 1 task; ITEMS as above. First the long-limit results are packed for the copy to the Mac.
  unset DREAMLITE_KV_GB; export DREAMLITE_GPU_FRAC=0.90
  [ -e /bucket/dl_long.tgz ] || { tar czf /bucket/dl_long.tgz -C $O long; ls -la /bucket/dl_long.tgz; }
  for it in $ITEMS; do
    ad=""; [ "$it" = "${it%%:*}" ] || ad="--adapter $O/adapters/${it#*:}"
    echo "=== $(date -u +%H:%M:%S) code ${it%%:*}"; timeout -k 60 "$(left)" python -m dreamlite.humaneval --tag "${it%%:*}" $ad --out $O/code
  done
  tar czf /bucket/dl_code.tgz -C $O code; ls -la /bucket/dl_code.tgz
  echo "=== CODE OK"
else
  timeout -k 60 "$(left)" python -m dreamlite.cycles --name "${NAME:-cot}" --seed "$SEED" --dreams $D --cycles "${CYCLES:-3}" --steps "${STEPS:-200}" \
    --patience "${PATIENCE:-1000}" --deadline $(( STOP_AT - 900 )) --out $O
  echo "=== RUN OK"
fi
