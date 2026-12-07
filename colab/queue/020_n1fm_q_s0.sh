# Amount: a quarter pass (50k tokens) over cleaned night-1 pairs.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm_q_s0 results/dream/nights/dream_s0_n1.kept.fm.jsonl --budget_tokens 50000 --seed 0
