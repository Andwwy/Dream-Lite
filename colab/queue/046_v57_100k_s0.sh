# vote arm (v57_100k_s0), --budget_tokens 100000 --seed 0. Final check: configuration fixed in LOG.md (07:40) before any test number.
source "$(dirname "$0")/../lib.sh"
D=$(rr1_data vote | tail -n 1)
SETS=dev,gsmdev train_dev v57_100k_s0 $D --budget_tokens 100000 --seed 0
