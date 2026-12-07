# Learning rate 5e-5 (default 1e-4), cleaned night-1 pairs, one pass.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm_lr5e-5_s0 results/dream/nights/dream_s0_n1.kept.fm.jsonl --epochs 1 --seed 0 --lr 5e-5
