# vote arm (v57_s2), --epochs 1 --seed 2. Final check: configuration fixed in LOG.md (07:40) before any test number.
source "$(dirname "$0")/../lib.sh"
D=$(rr1_data vote | tail -n 1)
SETS=dev,gsmdev,math500,gsm8k train_dev v57_s2 $D --epochs 1 --seed 2
