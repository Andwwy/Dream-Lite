# Longer targets: rr1 samples, 5-7 of 8, keep the 2 LONGEST majority solutions (default: first 2), curated,
# one pass, training seed 0. Pod: vote-filtered targets are short (212 vs 345 chars) and fine-tuned models
# answer ~11% shorter; is target length the mechanism of the damage on answered problems?
source "$(dirname "$0")/../lib.sh"
S=$(rr1_samples | tail -n 1)
[ -s $R/nights/rr1_57long.jsonl ] || { $PY -m dreamlite.refilter $S $R/nights/rr1_57long.raw.jsonl --lo 5 --hi 7 --per_problem 2 --pick longest
  $PY -m dreamlite.curate $R/nights/rr1_57long.raw.jsonl $R/nights/rr1_57long.jsonl --first_match; }
train_dev rr1_57long_s0 $R/nights/rr1_57long.jsonl --epochs 1 --seed 0
