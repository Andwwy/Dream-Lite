# Label-free OPSD: the teacher's reference is the vote-winning night-1 dream (no gold), cleaned with
# curate --first_match (594 problems). Same recipe as the gold run that worked (clip 0, lr 2e-5, 10 steps),
# evaluated on dev + MATH-500, then paired McNemar vs base and vs gold OPSD step 10.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS=none SETS=dev,math500 opsd_dev opsd_dream10_clip0_lr2e5_s0 $REPO/results/dream/nights/dream_s0_n1.kept.fm.jsonl \
  --seed 0 --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0
mcnemar opsd_dream10_clip0_lr2e5_s0 b0_t4 math500
mcnemar opsd_dream10_clip0_lr2e5_s0 opsd_gold30_clip0_lr2e5_s0_step10 math500
