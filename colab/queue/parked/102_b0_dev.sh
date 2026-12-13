# Base model on the selection sets, same stack as the OPSD runs (reference for the dev numbers).
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE dev,gsmdev
