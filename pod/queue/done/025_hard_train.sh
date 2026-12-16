# Harder dreams: default 5-7 of 8 filter, curated targets; 3 passes, each scored on dev/gsmdev.
source /root/Dream-Lite/pod/lib.sh
[ -s $O/nights/hard.57.jsonl ] || filt $O/nights/hard.samples.jsonl $O/nights/hard.57.jsonl --lo 5 --hi 7 --per_problem 0
wc -l $O/nights/hard.57.jsonl
NOTE="hard night (levels 4-5 seeds), 5-7 filter, curated" sweep hard57 $O/nights/hard.57.jsonl 3
