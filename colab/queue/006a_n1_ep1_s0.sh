# Retry (first attempt OOM on the T4 before gradient checkpointing).
# Night 1 (seed 0) dreams, one pass. On the RTX 4090 this scored 47.2 on dev.
source "$(dirname "$0")/../lib.sh"
train_dev n1_ep1_s0 $NIGHT1 --epochs 1 --seed 0
