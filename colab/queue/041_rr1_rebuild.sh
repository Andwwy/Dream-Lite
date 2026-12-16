# Rebuild the rr1 samples if the VM was recycled (80 min on a T4); no training.
source "$(dirname "$0")/../lib.sh"
rr1_samples
[ -s $R/results/rr1.json ] && result rr1 || true
