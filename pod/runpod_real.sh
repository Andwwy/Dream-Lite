#!/usr/bin/env bash
# One RunPod pod (1 RTX PRO 6000, 96 GB): the control "are dreams needed?" for one seed (POD_LOG.md, 2026-12-17 21:50).
# Cycle 2 on real MATH-train questions, from that seed's cycle-1 model. Same package versions and memory split as pod/gcp_job.sh.
#   SEED=0 START=cot_s0_c1_k48 ADAPTER=cot_s0_c1.step48.pt STOP_AT=<unix time> nohup bash /root/Dream-Lite/pod/runpod_real.sh &
# Copied from the Mac before: /workspace/runs/adapters/$ADAPTER and /workspace/runs/results/$START.json.
set -euo pipefail
: "${SEED:?}" "${START:?}" "${ADAPTER:?}" "${STOP_AT:?}"
O=/workspace/runs; mkdir -p $O/logs
exec > >(tee -a $O/logs/real_s$SEED.log) 2>&1
left() { echo $(( STOP_AT - $(date +%s) )); }
[ "$(left)" -gt 300 ] || { echo "past STOP_AT"; exit 0; }
echo "real seed $SEED from $START, $(( $(left) / 60 )) min left"; nvidia-smi
cd /root/Dream-Lite; cat CODE_VERSION
ls -la $O/adapters/$ADAPTER $O/results/$START.json
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
[ -d /root/venv ] || uv venv -q --python 3.12 /root/venv
. /root/venv/bin/activate
uv pip install -q vllm==0.34.0 torch==2.14.0 transformers==5.22.2 sympy==1.14.0 antlr4-python3-runtime==4.11.1 datasets
python -c "from importlib.metadata import version as v; print(*(p + '=' + v(p) for p in ('vllm','torch','transformers','sympy','datasets','antlr4-python3-runtime')))"
export HF_HOME=/root/hf DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in $(seq 20); do
  python -c "
from huggingface_hub import snapshot_download
from dreamlite import data
from dreamlite.train import BASE
print('model at', snapshot_download(BASE))
print('problems', *(len(x) for x in (*data.math_train_dev(), data.math_test())))" && break
  [ "$i" -lt 20 ] || { echo "download failed"; exit 1; }
  sleep 30
done
export HF_HUB_OFFLINE=1
export DREAMLITE_TRAIN_FRAC=${TRAIN_FRAC:-0.40} DREAMLITE_KV_GB=30 DREAMLITE_GPU_FRAC=0.40      # as in gcp_job.sh: training 38 GB, quiz 30 GB of cache plus the model. TRAIN_FRAC=0.55 after an out-of-memory stop: real questions are longer
timeout -k 60 "$(left)" python -m dreamlite.cycles --name real --seed "$SEED" --dreams unused --real --first_cycle 2 --cycles 2 --light \
  --start_tag "$START" --start_adapter $O/adapters/$ADAPTER --steps 200 --patience 1000 --deadline $(( STOP_AT - 900 )) --out $O
echo "=== REAL OK"
