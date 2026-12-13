# OPSD, vote-winning dream as the reference (no labels): night-1 dreams (594 problems, the majority
# solution as reference). Same settings as 103.
source "$(dirname "$0")/../lib.sh"
opsd_dev opsd_dream_s0 $NIGHT1 --seed 0 --save_every 50
