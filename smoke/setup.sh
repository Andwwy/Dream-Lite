#!/usr/bin/env bash
# One-time setup on a fresh RunPod pod (PyTorch template). Takes a few minutes.
# The venv lives on the container disk (fast, erased when the pod stops);
# model weights, datasets and results live on the /workspace volume.
set -euo pipefail
mkdir -p /workspace/hf /workspace/runs
uv venv /root/venv --python 3.12
# Pinned to what jobs 010-130 ran (logs, POD_LOG.md): a new vLLM, torch or transformers changes the numerics.
# sympy 1.14.0 is what the CPU tests pass with; answers.py needs its parse_latex(strict=).
uv pip install --python /root/venv/bin/python "vllm==0.34.0" "torch==2.14.0" "transformers==5.22.2" "sympy==1.14.0" \
  datasets "antlr4-python3-runtime==4.11.1"
