# fmt arm (fmt_s0), --epochs 1 --seed 0. Final check: configuration fixed in LOG.md (07:40) before any test number.
source "$(dirname "$0")/../lib.sh"
D=$(rr1_data fmt | tail -n 1)
SETS=dev,gsmdev,math500,gsm8k train_dev fmt_s0 $D --epochs 1 --seed 0
