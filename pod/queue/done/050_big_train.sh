# Big night (16,000 dreamed problems): default 5-7 vote filter vs a format-only control with the same
# number of problems (any problem with an answer, a random answered sample, votes ignored). Both curated,
# both trained at the fixed 2.11M-token budget with every pass saved (pass 1 = a 1-pass run).
source /root/Dream-Lite/pod/lib.sh
S=$O/nights/big.samples.jsonl
[ -s $S ] || cat $O/nights/big_c0{0,1,2,3}.samples.jsonl > $S
[ -s $O/nights/big.57.jsonl ] || filt $S $O/nights/big.57.jsonl --lo 5 --hi 7 --per_problem 0
NQ=$($PY -c "import json,sys;print(len({json.loads(l)['problem'] for l in open(sys.argv[1])}))" $O/nights/big.57.jsonl)
echo "kept problems: $NQ"
[ -s $O/nights/big.any.jsonl ] || filt $S $O/nights/big.any.jsonl --lo 1 --hi 8 --any_sample --per_problem 0 --max_problems $NQ --seed 0
wc -l $O/nights/big.57.jsonl $O/nights/big.any.jsonl
NOTE="big night 5-7 filter, curated, budget T" sweep big57 $O/nights/big.57.jsonl T
NOTE="big night format-only control (any agree, random answered sample), curated, budget T" sweep bigany $O/nights/big.any.jsonl T
