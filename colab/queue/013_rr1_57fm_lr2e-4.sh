# Learning rate 2e-4 on the current best data, 1 pass, seed 0.
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
[ -s $R/nights/rr1_57fm.jsonl ] || { $PY -m dreamlite.refilter $S $R/nights/rr1_57.raw.jsonl --lo 5 --hi 7 --per_problem 2
  $PY -m dreamlite.curate $R/nights/rr1_57.raw.jsonl $R/nights/rr1_57fm.jsonl --first_match; }
train_dev rr1_57fm_lr2e-4 $R/nights/rr1_57fm.jsonl --epochs 1 --seed 0 --lr 2e-4
