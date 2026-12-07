# The matched format-only control (bigany 100k) had 3 seeds against 8 for the chosen recipe; give it seeds 3-7 so
# the recipe-vs-control test compares 8 vs 8 seeds. No new selection: same two configurations, fixed beforehand.
source /root/Dream-Lite/pod/lib.sh
for s in 3 4 5 6 7; do
  SETS=dev,gsmdev,math500,gsm8k,mathtest NOTE="big night format-only control, 100k tokens, seed $s (final, control seeds)" \
    train_dev bigany_100k_s$s $O/nights/big.any.jsonl --budget_tokens 100000 --seed $s
done
