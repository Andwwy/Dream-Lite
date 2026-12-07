# Amount: cleaned night-1 pairs, two passes.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm_ep2_s0 results/dream/nights/dream_s0_n1.kept.fm.jsonl --epochs 2 --seed 0
