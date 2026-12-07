# One solution per problem (cleaned), two passes = same tokens as two solutions x one pass.
source "$(dirname "$0")/../lib.sh"
train_dev n1fm1_ep2_s0 results/dream/nights/dream_s0_n1.kept.fm1.jsonl --epochs 2 --seed 0
