# Big night, greedy solutions for every problem with any answer, then:
#   null: 2,256 random problems, the base model's own greedy solution as target (no new information; measures
#         what a LoRA perturbation alone does to the answered subset), 200k tokens, 3 seeds
#   fix:  problems with agree 5-8 whose greedy answer differs from the majority, majority samples, 1 pass, 3 seeds
source /root/Dream-Lite/pod/lib.sh
G=$O/nights/big.greedy.jsonl
[ -s $G ] || { step "greedy solve"; $PY -m dreamlite.greedy solve $O/nights/big.samples.jsonl $G --min_agree 1; }
[ -s $O/nights/big.null.jsonl ] || { $PY -m dreamlite.greedy build $G $O/nights/big.null.raw.jsonl --mode null --lo 1 --hi 8 --max_problems 2256; \
   $PY -m dreamlite.curate $O/nights/big.null.raw.jsonl $O/nights/big.null.jsonl --first_match --per_problem 2; }
[ -s $O/nights/big.fix.jsonl ] || { $PY -m dreamlite.greedy build $G $O/nights/big.fix.raw.jsonl --mode fix --lo 5 --hi 8; \
   $PY -m dreamlite.curate $O/nights/big.fix.raw.jsonl $O/nights/big.fix.jsonl --first_match --per_problem 2; }
wc -l $O/nights/big.null.jsonl $O/nights/big.fix.jsonl
for s in 0 1 2; do
  NOTE="big night null control (own greedy text), 200k tokens, seed $s" train_dev bignull_200k_s$s $O/nights/big.null.jsonl --budget_tokens 200000 --seed $s
  NOTE="big night fix set (greedy != majority, agree 5-8), 1 pass, seed $s" train_dev bigfix_1p_s$s $O/nights/big.fix.jsonl --epochs 1 --seed $s
done
