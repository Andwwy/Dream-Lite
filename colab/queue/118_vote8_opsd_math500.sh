# Majority vote (k=8, temperature 0.8) on MATH-500 for the base model and both gold OPSD step-10
# checkpoints (clip 0, lr 2e-5, seeds 0 and 1), all on the T4 stack, so B1 has a same-stack base.
# Then paired McNemar tests: each OPSD vote vs base vote, and each OPSD vote vs its own greedy run.
source "$(dirname "$0")/../lib.sh"
vote8() {  # vote8 <tag> <model dir>
  has "$1" math500 || $PY -m dreamlite.evaluate --model "$2" --tag "$1" --sets math500 --k 8 --out $R
  result "$1"
}
vote8 b1_t4 $BASE
for pair in "opsd_gold30_clip0_lr2e5_s0_step10_vote8 opsd_gold30_clip0_lr2e5_s0.step10.pt" \
            "opsd_gold10_clip0_lr2e5_s1_vote8 opsd_gold10_clip0_lr2e5_s1.pt"; do
  set -- $pair
  t=$1
  if ! has "$t" math500; then
    [ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$R/adapters/$2" --out "$M/$t"
    vote8 "$t" "$M/$t"
    rm -rf "$M/$t"
  else
    result "$t"
  fi
  mcnemar "$t" b1_t4 math500
done
mcnemar opsd_gold30_clip0_lr2e5_s0_step10_vote8 opsd_gold30_clip0_lr2e5_s0_step10 math500
mcnemar opsd_gold10_clip0_lr2e5_s1_vote8 opsd_gold10_clip0_lr2e5_s1 math500
mcnemar b1_t4 b0_t4 math500
