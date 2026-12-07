# Retry (first attempt OOM on the T4 before gradient checkpointing).
# Noise floor: night-1 pairs, one pass, training seed 1.
source "$(dirname "$0")/../lib.sh"
train_dev n1_ep1_s1 $NIGHT1 --epochs 1 --seed 1
