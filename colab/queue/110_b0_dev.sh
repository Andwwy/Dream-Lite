# Base model on the selection sets (rerun after the Dec 13 runtime loss: its outputs are needed for the
# answered/unanswered split in the OPSD RESULT lines). Earlier run: dev 45.8, gsmdev 83.2.
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE dev,gsmdev
