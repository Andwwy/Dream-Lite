# More solutions per problem: every distinct majority solution (up to 7), agreement 5-7, curated
# (per_problem 4 after cleaning), one pass.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_57all.raw.jsonl --lo 5 --hi 7 --per_problem 0
$PY -m dreamlite.curate $R/nights/rr1_57all.raw.jsonl $R/nights/rr1_57p4fm.jsonl --first_match --per_problem 4
train_dev rr1_57p4fm $R/nights/rr1_57p4fm.jsonl --epochs 1 --seed 0
