# Two independent votes: rr1 (seed 1) agreement 5-7 AND night-1 (seed 0) agreement >= 5 with the same
# majority answer. Curated, 1 pass, seed 0. Is rr1's edge over night-1 cleaner labels or luck?
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_x_n1.raw.jsonl --lo 5 --hi 7 --per_problem 2 \
    --agree_with results/dream/nights/dream_s0_n1.all.jsonl --agree_min 5
$PY -m dreamlite.curate $R/nights/rr1_x_n1.raw.jsonl $R/nights/rr1_x_n1.jsonl --first_match
train_dev rr1_x_n1 $R/nights/rr1_x_n1.jsonl --epochs 1 --seed 0
