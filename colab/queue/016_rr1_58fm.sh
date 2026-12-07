# Filter band: agreement 5-8 of 8 (adds unanimous problems), rr1 samples, curated, one pass.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_58.raw.jsonl --lo 5 --hi 8 --per_problem 2
$PY -m dreamlite.curate $R/nights/rr1_58.raw.jsonl $R/nights/rr1_58fm.jsonl --first_match
train_dev rr1_58fm $R/nights/rr1_58fm.jsonl --epochs 1 --seed 0
