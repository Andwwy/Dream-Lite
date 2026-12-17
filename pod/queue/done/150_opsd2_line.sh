# Was the old "step-by-step" instruction the source of job 130's +5? Job 140's voted arm with only that line put back
# in the teacher's prompt (--step_line): same problems, references, seeds, recipe and scoring. Compare with opsd2_voted
# and c2_base from job 140. Estimate: 3 x about 16 min (the old models' long answers were slower) + 8 min setup, $0.90.
# Safe to restart: finished runs are skipped.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$REPO/results/overnight_pod/nights/teach6

step "CPU tests"
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_opsd.py

for s in 0 1 2; do
  t=opsd2_votedline_s$s
  step "train $t"
  args="--ref $D.voted.jsonl --step_line --tag $t --seed $s --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out $O"
  has $t train || $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 2 \
    || { step "retry $t with less memory"; DREAMLITE_GRAD_CKPT=1 $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 1; }
  has $t mathtest || $PY -m dreamlite.quiz --adapter $O/adapters/$t.pt --tag $t --mathtest --out $O
  step "done $t"
done
step "all done"
