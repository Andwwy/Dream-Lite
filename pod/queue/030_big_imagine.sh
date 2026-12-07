# More distinct dreams: one large imagine (16,000 valid problems), split into 4 chunks for rehearsal.
source /root/Dream-Lite/pod/lib.sh
has big imagine || { step imagine; $PY -m dreamlite.imagine --tag big --seed 11 --n 16000 --save_raw --out $O; }
cd $O/nights && split -n l/4 -d --additional-suffix=.jsonl big.problems.jsonl big_c && wc -l big_c*.jsonl
result big "big night imagine"
