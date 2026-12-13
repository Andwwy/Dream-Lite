# Final check reference: base model on the T4 test sets (always part of the final comparison).
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE math500,gsm8k
