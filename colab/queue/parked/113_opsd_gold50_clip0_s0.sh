# Same as 111 but with --clip 0 (plain forward KL, no per-term clip). Test of the clip explanation for
# 111's length blow-up: a term clipped at 0.05 gives no pull toward a token the teacher strongly prefers,
# while that token still sits in the softmax of the unclipped terms, so the student is pushed away from
# it (e.g. from ending the solution). If the clip is the cause, rollout length should stay near base here.
source "$(dirname "$0")/../lib.sh"
EVAL_STEPS="10 30" STEP_SETS=dev opsd_dev opsd_gold50_clip0_s0 gold --seed 0 --steps 50 --save_every 10 --clip 0
