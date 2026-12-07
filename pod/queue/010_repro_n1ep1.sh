# Reproduction: the night-1 one-pass adapter (dev 47.2 on the 4090 in November) under tonight's vLLM.
# The merged model is kept: night 2 starts from it.
source /root/Dream-Lite/pod/lib.sh
KEEP_MERGED=1 NOTE="night-1 dev-stopped adapter (fixes/dream_ckpt.ep1.pt), Nov dev 47.2" \
  eval_adapter n1ep1 /workspace/runs/fixes/adapters/dream_ckpt.ep1.pt dev,gsmdev
