# LoRA rank 64, cleaned night-1 pairs, one pass.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm_r64_s0 results/dream/nights/dream_s0_n1.kept.fm.jsonl --epochs 1 --seed 0 --rank 64
