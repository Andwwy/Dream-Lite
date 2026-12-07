# Third seed for the hard-night 1-pass runs (gsmdev +2.6 on 2 seeds, CI includes 0).
source /root/Dream-Lite/pod/lib.sh
NOTE="hard night 5-7 curated, 1 pass, seed 2" train_dev hard57_1p_s2 $O/nights/hard.57.jsonl --epochs 1 --seed 2
NOTE="hard night, greedy targets where greedy = majority, 1 pass, seed 2" train_dev hardlow_1p_s2 $O/nights/hard.low.jsonl --epochs 1 --seed 2
