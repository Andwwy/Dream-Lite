# Dose curve with distinct dreams: big.57 trained on 100k / 200k / 350k tokens (1/7, 2/7, 1/2 of a pass; night-1's
# whole pass is ~200k), 3 seeds each, and the format-only control at 200k. Pass 1 of big57 (703k) already loses.
source /root/Dream-Lite/pod/lib.sh
for s in 0 1 2; do
  for k in 100 200 350; do
    NOTE="big night 5-7 curated, ${k}k tokens, seed $s" train_dev big57_${k}k_s$s $O/nights/big.57.jsonl --budget_tokens ${k}000 --seed $s
  done
  NOTE="big night format-only control, 200k tokens, seed $s" train_dev bigany_200k_s$s $O/nights/big.any.jsonl --budget_tokens 200000 --seed $s
done
