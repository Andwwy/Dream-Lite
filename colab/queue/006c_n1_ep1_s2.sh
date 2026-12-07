# Retry (first attempt OOM on the T4 before gradient checkpointing).
# Noise floor: night-1 pairs, one pass, training seed 2.
source "$(dirname "$0")/../lib.sh"
train_dev n1_ep1_s2 $NIGHT1 --epochs 1 --seed 2
