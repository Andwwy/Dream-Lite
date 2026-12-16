# Night-1 pairs, 1 pass: training-seed noise floor on this pod, raw vs curated (--first_match) targets.
# n1ep1 (the November seed-0 adapter) scored dev 45.8 here = b0_pod: is the 1-pass gain real at all?
source /root/Dream-Lite/pod/lib.sh
FM=$O/nights/n1.fm.jsonl
[ -s $FM ] || $PY -m dreamlite.curate $NIGHT1 $FM --first_match --per_problem 2
for s in 1 2; do NOTE="night-1 raw pairs, 1 pass, seed $s" train_dev n1raw_1p_s$s $NIGHT1 --epochs 1 --seed $s; done
for s in 0 1 2; do NOTE="night-1 curated (first_match), 1 pass, seed $s" train_dev n1fm_1p_s$s $FM --epochs 1 --seed $s; done
