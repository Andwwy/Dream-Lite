# Night 2: imagine + rehearse with the best night-1 model, train a new LoRA on top of it.
# The start model is picked at run time by dev+gsmdev among night-1-style runs (selection sets only).
source /root/Dream-Lite/pod/lib.sh
PICK=$O/night2_start.txt
[ -s $PICK ] || $PY - $O > $PICK <<'PY'
import json, sys, os
O = sys.argv[1]
cands = ["n1fm_1p_s0", "n1fm_1p_s1", "n1fm_1p_s2", "big57_ep1", "big57_ep2", "big57_fin", "hard57_ep1", "hard57_ep2"]
sc = {}
for t in cands:
    f = f"{O}/results/{t}.json"
    if os.path.exists(f):
        d = json.load(open(f))
        if "dev" in d and "gsmdev" in d:
            sc[t] = d["dev"]["accuracy"] + d["gsmdev"]["accuracy"]
best = max(sc, key=sc.get)
print(best)
print(json.dumps(sc), file=sys.stderr)
PY
START=$(head -1 $PICK); echo "night 2 starts from $START"
case $START in big57_ep*) AD=$O/adapters/big57.${START#big57_}.pt;; big57_fin) AD=$O/adapters/big57.pt;;
  hard57_ep*) AD=$O/adapters/hard57.${START#hard57_}.pt;; *) AD=$O/adapters/$START.pt;; esac
N1=$M/n2start
[ -d $N1 ] || $PY -m dreamlite.merge --adapter $AD --out $N1
has n2 imagine  || { step imagine;  $PY -m dreamlite.imagine --tag n2 --seed 31 --n 8000 --model $N1 --save_raw --out $O; }
has n2 rehearse || { step rehearse; $PY -m dreamlite.rehearse --tag n2 --seed 31 --model $N1 --questions $O/nights/n2.problems.jsonl \
                       --subdir nights --out $O --save_samples; }
result n2 "night 2 generation from $START"
[ -s $O/nights/n2.57.jsonl ] || filt $O/nights/n2.samples.jsonl $O/nights/n2.57.jsonl --lo 5 --hi 7 --per_problem 0
wc -l $O/nights/n2.57.jsonl
BASE_MODEL=$N1 NOTE="night 2 on top of $START, 5-7 filter, curated, budget T" sweep n2_57 $O/nights/n2.57.jsonl T
