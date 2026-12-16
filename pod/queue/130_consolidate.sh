# Three ways to consolidate the same 325 voted dreams (teach5), 3 seeds each, then the quiz and the MATH test set.
#   opsd_voted     OPSD, the teacher sees a solution with the voted answer
#   opsd_outvoted  OPSD, the teacher sees a finished solution with another answer (control)
#   tpair          winner = the voted solution, loser = the model's own greedy solution (ScPO loss, steady steps)
# OPSD is dreamlite/opsd.py from origin/chengming/opsd, with the recipe of the gold run that worked there.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$O/nights/teach5

score() {     # <tag> <adapter>
  $PY -m dreamlite.merge --adapter $2 --out $M/$1
  $PY -m dreamlite.quiz --model $M/$1 --tag $1 --mathtest
  rm -rf $M/$1
  step "done $1"
}
opsd() {      # <voted|outvoted> <seed>
  local t=opsd_$1_s$2
  step "train $t"
  local args="--ref $D.$1.jsonl --tag $t --seed $2 --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out $O"
  $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 2 \
    || { step "retry $t with less memory"; DREAMLITE_GRAD_CKPT=1 $PY -m dreamlite.opsd $args --gen_batch 16 --micro_batch 1; }
  score $t $O/adapters/$t.pt
}
opsd voted 0
opsd outvoted 0
step "train tpair"
$PY -m dreamlite.pairs train $D --prefix t --arms pair --seeds 0,1,2 --step_pairs 16 --decay --warmup 3 --ckpt_pairs 0
score t_pair_s0_b $O/adapters/t_pair_s0_b.pt
for s in 1 2; do opsd voted $s; opsd outvoted $s; score t_pair_s${s}_b $O/adapters/t_pair_s${s}_b.pt; done
step "base"; $PY -m dreamlite.quiz --model "$BASE" --tag c_base --mathtest
step "all done"
