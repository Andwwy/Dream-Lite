# Second seed of the MATH-500 result (job 116: seed-0 step 10 scored 42.4 vs base 36.2, won 72 / lost 41,
# p=0.005). Same recipe, seed 1, stopped at step 10 (the LR is constant with no warmup, so this matches step 10
# of a longer run). Dev and MATH-500 on the final adapter, then McNemar vs base. About 1.5 h on a T4.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS=none SETS=dev,math500 opsd_dev opsd_gold10_clip0_lr2e5_s1 gold --seed 1 --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0
mcnemar opsd_gold10_clip0_lr2e5_s1 b0_t4 math500
