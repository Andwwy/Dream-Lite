# A second, larger hard night: level 4-5 seeds, --stop_par (problems end at the first blank line), 8,000 problems.
# Tests whether the hard-night gsmdev lead holds on fresh dreams; 1 pass, 3 seeds.
source /root/Dream-Lite/pod/lib.sh
has hard2 imagine  || { step imagine; $PY -m dreamlite.imagine --tag hard2 --seed 41 --n 8000 --levels 4,5 --stop_par --save_raw --out $O; }
has hard2 rehearse || { step rehearse; $PY -m dreamlite.rehearse --tag hard2 --seed 41 --questions $O/nights/hard2.problems.jsonl \
                         --subdir nights --out $O --save_samples; }
result hard2 "hard night 2: levels 4,5, stop_par, 8000"
[ -s $O/nights/hard2.57.jsonl ] || filt $O/nights/hard2.samples.jsonl $O/nights/hard2.57.jsonl --lo 5 --hi 7 --per_problem 0
wc -l $O/nights/hard2.57.jsonl
for s in 0 1 2; do NOTE="hard night 2 (stop_par) 5-7 curated, 1 pass, seed $s" train_dev hard2_1p_s$s $O/nights/hard2.57.jsonl --epochs 1 --seed $s; done
