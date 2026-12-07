# Is the loss on answered dev problems caused by training on T=0.8 samples? Hard night, same 434 problems:
#   low: greedy solution as the target when it agrees with the majority (else majority samples)
#   fix: only problems whose greedy answer differs from the majority (agree 5-8), majority samples
# Each 1 pass, seeds 0 and 1; hard57 1 pass seed 1 for pairing with hard57_ep1 (seed 0).
source /root/Dream-Lite/pod/lib.sh
G=$O/nights/hard.greedy.jsonl
[ -s $G ] || { step "greedy solve"; $PY -m dreamlite.greedy solve $O/nights/hard.samples.jsonl $G --min_agree 4; }
for v in low:5:7 fix:5:8; do
  IFS=: read mode lo hi <<< "$v"
  f=$O/nights/hard.$mode.jsonl
  [ -s $f ] || { $PY -m dreamlite.greedy build $G ${f%.jsonl}.raw.jsonl --mode $mode --lo $lo --hi $hi; \
                 $PY -m dreamlite.curate ${f%.jsonl}.raw.jsonl $f --first_match --per_problem 2; }
done
for s in 0 1; do
  NOTE="hard night, greedy targets where greedy = majority, 1 pass, seed $s" train_dev hardlow_1p_s$s $O/nights/hard.low.jsonl --epochs 1 --seed $s
  NOTE="hard night, only greedy != majority problems (agree 5-8), 1 pass, seed $s" train_dev hardfix_1p_s$s $O/nights/hard.fix.jsonl --epochs 1 --seed $s
done
NOTE="hard night 5-7 curated, 1 pass, seed 1" train_dev hard57_1p_s1 $O/nights/hard.57.jsonl --epochs 1 --seed 1
