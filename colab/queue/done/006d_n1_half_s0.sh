# Retry (first attempt OOM on the T4 before gradient checkpointing).
# Amount of training: half a pass over night-1 pairs (one pass = 199,866 tokens).
source "$(dirname "$0")/../lib.sh"
train_dev n1_half_s0 $NIGHT1 --budget_tokens 100000 --seed 0
