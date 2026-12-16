# Job 110 again with ScPO's steps: every step averages 16 random pairs and the learning rate decays to zero.
# Same 2,980 pairs, one pass, winners only against winner/loser pairs, 3 seeds each; same quiz (3 tries + greedy).
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512
step train
$PY -m dreamlite.pairs train $O/nights/pairs --prefix steady --arms pair,win --seeds 0,1,2 --step_pairs 16 --decay --warmup 20 --ckpt_pairs 0
for arm in pair win; do for s in 0 1 2; do
  t=steady_${arm}_s${s}_b
  $PY -m dreamlite.merge --adapter $O/adapters/$t.pt --out $M/$t
  $PY -m dreamlite.quiz --model $M/$t --tag $t
  rm -rf $M/$t
  step "done $t"
done; done
