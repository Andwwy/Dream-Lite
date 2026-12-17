# Round 2 of the voted/outvoted pairs, as ScPO and IRPO do it: the round 1 model (job 170, p10_pair) dreams new problems, solves each
# 8 times, votes, and is trained on the new pairs only, with itself as the DPO reference.
# Dreaming, vote bar (4 of 8) and training settings are round 1's, so only the model differs. SEEDS picks the seeds, so several pods can share the work.
# Estimate per seed: dream 10 min, solve 55, train 22, score 2 x 4 = about 95 min, $1.40.
# Safe to restart: finished steps are skipped. The volume is nearly full, so everything new goes to the pod's own disk.
source /root/Dream-Lite/pod/lib.sh
R1=$O/adapters                        # round 1's models, on the volume
O=/root/o; mkdir -p $O/results $O/adapters $O/nights $O/outputs
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$O/nights
for s in ${SEEDS:?}; do [ -s $R1/p10_pair_s${s}_b.pt ] || { echo "no round 1 model for seed $s"; exit 1; }; done

step "CPU tests"
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_pairs.py
case " $SEEDS " in *" 0 "*)
  step "untrained model on this pod"
  has r2_untrained mathtest || $PY -m dreamlite.quiz --tag r2_untrained --mathtest --out $O;;
esac
for s in $SEEDS; do
  m=$R1/p10_pair_s${s}_b.pt t=r2_s$s
  step "round 1 model again $s"          # the same file must score as it did in job 170 (40.9, 40.8, 41.0 on MATH 4,500)
  has p10_pair_s${s}_b2 mathtest || $PY -m dreamlite.quiz --adapter $m --tag p10_pair_s${s}_b2 --mathtest --out $O
  step "dream $t"
  has $t imagine || $PY -m dreamlite.imagine --adapter $m --tag $t --seed $((200 + s)) --n 16000 --out $O
  [ "$(wc -l < $N/$t.problems.jsonl)" -ge 7500 ] || { echo "too few dreams"; exit 1; }
  step "solve $t"
  has $t rehearse || $PY -m dreamlite.rehearse --adapter $m --tag $t --seed $((200 + s)) --questions $N/$t.problems.jsonl --subdir nights --save_samples --out $O
  step "pairs $t"
  $PY -m dreamlite.pairs build $N/$t.samples.jsonl $N/$t.pairs --min_votes 4 --held 300 | tee $N/$t.build.json
  step "train $t"
  has r2_pair_s${s}_b train || $PY -m dreamlite.pairs train $N/$t.pairs --init $m --prefix r2 --arms pair --seeds $s \
    --epochs 10 --step_pairs 16 --decay --warmup 20 --ckpt_pairs 0 --lr 2e-5 --out $O
  step "score r2_pair_s${s}_b"
  has r2_pair_s${s}_b mathtest || $PY -m dreamlite.quiz --adapter $O/adapters/r2_pair_s${s}_b.pt --tag r2_pair_s${s}_b --mathtest --out $O
  step "done $s"
done
step "all done"
