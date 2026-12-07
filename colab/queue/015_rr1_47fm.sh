# Filter band: agreement 4-7 of 8 (analysis predicts worse: 47% ill-posed at 3-4), rr1 samples, curated, one pass.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_47.raw.jsonl --lo 4 --hi 7 --per_problem 2
$PY -m dreamlite.curate $R/nights/rr1_47.raw.jsonl $R/nights/rr1_47fm.jsonl --first_match
train_dev rr1_47fm $R/nights/rr1_47fm.jsonl --epochs 1 --seed 0
