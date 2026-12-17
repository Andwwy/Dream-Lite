# Is the voted solution needed? Job 150 with no reference: the teacher reads only the step-by-step line (--line_only), the prompt that
# gave the untrained model 43.9 in job 165. --ref names the same 325 problems. Estimate: 3 x 16 min + 8 min setup, $0.90.
# Safe to restart: finished runs are skipped.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$REPO/results/overnight_pod/nights/teach6

step "CPU tests"
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_opsd.py

for s in 0 1 2; do
  t=opsd2_lineonly_s$s
  step "train $t"
  args="--ref $D.voted.jsonl --line_only --tag $t --seed $s --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out $O"
  has $t train || $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 2 \
    || { step "retry $t with less memory"; DREAMLITE_GRAD_CKPT=1 $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 1; }
  has $t mathtest || $PY -m dreamlite.quiz --adapter $O/adapters/$t.pt --tag $t --mathtest --out $O
  step "done $t"
done
step "all done"
