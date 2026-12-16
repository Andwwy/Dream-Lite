# Rerun of 120, which was interrupted during gold seed 1 and marked FAILED. Finished models are skipped.
# GSM8K test (1,319 problems, greedy) as a held-out transfer benchmark: never used for training or for
# picking checkpoints. Scores base and the three OPSD step-10 models, then McNemar vs base.
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE gsm8k
for pair in "opsd_gold30_clip0_lr2e5_s0_step10 opsd_gold30_clip0_lr2e5_s0.step10.pt" \
            "opsd_gold10_clip0_lr2e5_s1 opsd_gold10_clip0_lr2e5_s1.pt" \
            "opsd_dream10_clip0_lr2e5_s0 opsd_dream10_clip0_lr2e5_s0.pt"; do
  set -- $pair; t=$1
  if ! has "$t" gsm8k; then
    [ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$R/adapters/$2" --out "$M/$t"
    eval_model "$t" "$M/$t" gsm8k; rm -rf "$M/$t"
  else result "$t"; fi
  mcnemar "$t" b0_t4 gsm8k
done
mcnemar opsd_dream10_clip0_lr2e5_s0 opsd_gold30_clip0_lr2e5_s0_step10 gsm8k
