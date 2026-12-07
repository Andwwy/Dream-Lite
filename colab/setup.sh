#!/usr/bin/env bash
# One-time setup on a Colab T4 runtime (same packages as smoke/setup.sh on the pod).
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p /content/hf /content/runs /content/merged
if [ ! -x /content/venv/bin/python ]; then
  command -v uv >/dev/null || pip install -q uv
  uv venv -q /content/venv --python 3.12
  uv pip install -q --python /content/venv/bin/python vllm datasets sympy "antlr4-python3-runtime==4.11.1"
fi
/content/venv/bin/python -c "import vllm, torch, transformers; print('SETUP OK vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
