# ScPO at ScPO's training length: winner/loser pairs chosen by vote, 10 passes, 16 pairs a step, cosine decay (about 1,730 steps),
# against the same training on the winners alone. Pairs rebuilt from the corrected votes (pairs2: 2,771 train, 300 held out).
# lr 2e-5, not job 120's 1e-4: ScPO takes many small steps (5e-6), and at 1e-4 one pass already broke seeds. 2e-5 on this
# LoRA is our estimate of ScPO's step size, not a tuned value. Seed by seed with both arms, so a cut leaves whole seeds.
# Estimate from job 120 (about 165 s a pass): 3 x (27 + 24 min training + 2 x 7 min scoring) = 3 h 15 min, $2.90.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step "CPU tests"
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_pairs.py
for s in 0 1 2; do
  for arm in pair win; do
    t=p10_${arm}_s${s}_b
    step "train $t"
    has $t train || $PY -m dreamlite.pairs train $REPO/results/overnight_pod/nights/pairs2 --prefix p10 --arms $arm --seeds $s \
      --epochs 10 --step_pairs 16 --decay --warmup 20 --ckpt_pairs 0 --lr 2e-5 --out $O
    has $t mathtest || $PY -m dreamlite.quiz --adapter $O/adapters/$t.pt --tag $t --mathtest --out $O
    step "done $t"
  done
done
step "all done"
