# Seed 1: vote-filtered counterpart of 009: rr1 samples, agreement 5-7 of 8, 2 per problem, curate --first_match, one pass.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_57.raw.jsonl --lo 5 --hi 7 --per_problem 2
$PY -m dreamlite.curate $R/nights/rr1_57.raw.jsonl $R/nights/rr1_57fm.jsonl --first_match
train_dev rr1_57fm_s1 $R/nights/rr1_57fm.jsonl --epochs 1 --seed 1
