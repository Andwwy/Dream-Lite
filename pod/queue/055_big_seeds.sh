# Big night: training seeds 1 and 2 for the 5-7 filter and the format-only control (budget T, every pass saved).
source /root/Dream-Lite/pod/lib.sh
for s in 1 2; do
  NOTE="big night 5-7 filter, curated, budget T, seed $s" sweep big57s$s $O/nights/big.57.jsonl T --seed $s
  NOTE="big night format-only control, curated, budget T, seed $s" sweep biganys$s $O/nights/big.any.jsonl T --seed $s
done
