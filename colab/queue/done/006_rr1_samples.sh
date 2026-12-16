# Re-rehearse the 1,671 night-1 problems that had >= 3/8 agreement (seed 1), saving every sample,
# so filter variants need no new generation. Then train on the default filter (5-7 of 8, 2 per problem).
source "$(dirname "$0")/../lib.sh"
S=$R/nights/rr1.samples.jsonl
[ -s $S ] || $PY -m dreamlite.rehearse --tag rr1 --seed 1 --questions overnight/data/n1_agree3plus.jsonl \
    --subdir nights --out $R --save_samples
result rr1
$PY -m dreamlite.refilter $S $R/nights/rr1_57_p2.jsonl --lo 5 --hi 7 --per_problem 2
train_dev rr1_57_p2 $R/nights/rr1_57_p2.jsonl --epochs 1 --seed 0
