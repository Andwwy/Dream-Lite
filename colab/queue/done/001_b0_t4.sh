# Base model on the T4 in fp16: the reference every other Colab number is compared with.
# On the RTX 4090 in bf16 the base model scored 45.2 on dev.
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE dev,gsmdev
