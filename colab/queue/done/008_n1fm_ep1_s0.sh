# Clean targets: night-1 pairs cut after the first-matching final box (curate --first_match), one pass.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm_ep1_s0 results/dream/nights/dream_s0_n1.kept.fm.jsonl --epochs 1 --seed 0
