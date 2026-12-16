# Seed 1 of the format-only control: ignore the votes; 594 random problems from the rr1 samples, 2 random samples
# with any extractable answer each, cleaned with curate --first_match, one pass.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
$PY -m dreamlite.refilter $S $R/nights/rr1_fmt_s1.raw.jsonl --lo 0 --hi 8 --any_sample --max_problems 594 --per_problem 2
$PY -m dreamlite.curate $R/nights/rr1_fmt_s1.raw.jsonl $R/nights/rr1_fmt_s1.jsonl --first_match
train_dev rr1_fmt_s1 $R/nights/rr1_fmt_s1.jsonl --epochs 1 --seed 1
