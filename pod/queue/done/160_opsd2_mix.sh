# Job 140's setup with a mix of voted and outvoted references (teach6.mix: each of the 325 problems shows its voted
# solution with a chance equal to its vote share, else its outvoted one: 218 voted, 107 outvoted). No step-by-step line.
# Both kinds PULL the student: this is not ScPO's/IRPO's "learn from both", which pushes away from the loser.
# Compare with opsd2_voted, opsd2_outvoted and c2_base from job 140. Estimate: 3 x 12.5 min, $0.55.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do
  t=opsd2_mix_s$s
  step "train $t"
  args="--ref $REPO/results/overnight_pod/nights/teach6.mix.jsonl --tag $t --seed $s --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out $O"
  has $t train || $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 2 \
    || { step "retry $t with less memory"; DREAMLITE_GRAD_CKPT=1 $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 1; }
  has $t mathtest || $PY -m dreamlite.quiz --adapter $O/adapters/$t.pt --tag $t --mathtest --out $O
  step "done $t"
done
step "all done"
