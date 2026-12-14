# Gold OPSD, clip 0, with 4x learning rate (2e-5) and grad-norm cap 1.0 instead of 0.1.
# Runs 111/114 moved the model too little to change accuracy (lr 5e-6, and grad norms of 0.06-0.44 were often
# scaled down by the 0.1 cap); this checks whether a larger update gives a gain. 30 steps (~2.1 h) + evals fit in
# one ~4 h Colab runtime. Dev at steps 10 and 20, dev+gsmdev at step 30.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS="10 20" STEP_SETS=dev opsd_dev opsd_gold30_clip0_lr2e5_s0 gold --seed 0 --steps 30 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0
