# Retry of 113 (its resume crashed: the RNG state was loaded onto the GPU). Resumes opsd_gold50_clip0_s0 from step 40.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS="10 30" STEP_SETS=dev opsd_dev opsd_gold50_clip0_s0 gold --seed 0 --steps 50 --save_every 10 --clip 0
