# OPSD, gold reference (labels): 100 steps x 32 rollouts, paper settings; dev+gsmdev at steps 50 and 100.
source "$(dirname "$0")/../lib.sh"
opsd_dev opsd_gold_s0 gold --seed 0 --save_every 50
