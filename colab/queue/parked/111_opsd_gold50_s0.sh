# OPSD, gold reference (labels), paper settings but 50 steps x 32 rollouts (about 4 h on a T4).
# Saves every 10 steps with resume state, so a lost runtime costs at most 10 steps: rerun the notebook.
# Evaluates dev at steps 10 and 30, and dev+gsmdev at step 50, to see whether the growing solution
# length (263 -> 786 tokens by step 30 in the lost run) costs accuracy. Rollout texts: logs/<tag>.rollouts.jsonl.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS="10 30" STEP_SETS=dev opsd_dev opsd_gold50_s0 gold --seed 0 --steps 50 --save_every 10
