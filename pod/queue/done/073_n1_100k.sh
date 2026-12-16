# Same 100k-token dose on night-1 curated pairs (594 problems instead of 2,256): does diversity matter at low dose?
source /root/Dream-Lite/pod/lib.sh
for s in 0 1 2; do NOTE="night-1 curated, 100k tokens, seed $s" train_dev n1fm_100k_s$s $O/nights/n1.fm.jsonl --budget_tokens 100000 --seed $s; done
