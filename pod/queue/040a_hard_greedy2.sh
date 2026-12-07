# Re-run of 035 after its loop variable was clobbered by eval_model (fixed in lib.sh): the rest of the runs.
source /root/Dream-Lite/pod/lib.sh
for s in 0 1; do
  NOTE="hard night, only greedy != majority problems (agree 5-8), 1 pass, seed $s" train_dev hardfix_1p_s$s $O/nights/hard.fix.jsonl --epochs 1 --seed $s
  NOTE="hard night, greedy targets where greedy = majority, 1 pass, seed $s" train_dev hardlow_1p_s$s $O/nights/hard.low.jsonl --epochs 1 --seed $s
done
NOTE="hard night 5-7 curated, 1 pass, seed 1" train_dev hard57_1p_s1 $O/nights/hard.57.jsonl --epochs 1 --seed 1
