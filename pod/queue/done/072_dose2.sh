# Follow-up of the dose curve: 100k tokens of big.57 looked best on 3 seeds (dev 47.3, gsmdev 85.2, answered +3.7).
# 5 more seeds of it, its matched format-only control at 100k (3 seeds), and 50k (3 seeds).
source /root/Dream-Lite/pod/lib.sh
for s in 3 4 5 6 7; do NOTE="big night 5-7 curated, 100k tokens, seed $s" train_dev big57_100k_s$s $O/nights/big.57.jsonl --budget_tokens 100000 --seed $s; done
for s in 0 1 2; do
  NOTE="big night format-only control, 100k tokens, seed $s" train_dev bigany_100k_s$s $O/nights/big.any.jsonl --budget_tokens 100000 --seed $s
  NOTE="big night 5-7 curated, 50k tokens, seed $s" train_dev big57_50k_s$s $O/nights/big.57.jsonl --budget_tokens 50000 --seed $s
done
