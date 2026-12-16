# Winner/loser pair training (ScPO) against winners only and randomly assigned roles, 3 seeds each.
# Scored on the quiz: 500 dev problems, gold labels, average of 3 sampled tries (plus one greedy try).
# The full pass (_b) of every seed comes first; the ~640-pair checkpoints (_a) use whatever time is left.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512

quiz_arm() {     # <arm> <seed> <a|b>
  local t=pairs_$1_s$2_$3
  has $t quiz && return 0
  $PY -m dreamlite.merge --adapter $O/adapters/$t.pt --out $M/$t
  $PY -m dreamlite.quiz --model $M/$t --tag $t
  rm -rf $M/$t
  step "done $t"
}

[ -f $O/results/pairs_base.json ] || { step quiz base; $PY -m dreamlite.quiz --model "$BASE" --tag pairs_base; }
for s in 0 1 2; do
  while pgrep -f "dreamlite.pairs train" > /dev/null; do sleep 2; done
  [ -f $O/adapters/pairs_rand_s${s}_b.pt ] || { step "train seed $s"; $PY -m dreamlite.pairs train $O/nights/pairs --seeds $s; }
  for arm in pair win rand; do quiz_arm $arm $s b; done
done
for s in 0 1 2; do for arm in pair win rand; do quiz_arm $arm $s a; done; done
