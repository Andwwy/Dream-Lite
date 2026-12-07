# Harder dreams: few-shot seeds from MATH-train levels 4-5 only. 4,000 problems, all samples saved.
source /root/Dream-Lite/pod/lib.sh
has hard imagine  || { step imagine; $PY -m dreamlite.imagine --tag hard --seed 21 --n 4000 --levels 4,5 --save_raw --out $O; }
has hard rehearse || { step rehearse; $PY -m dreamlite.rehearse --tag hard --seed 21 --questions $O/nights/hard.problems.jsonl \
                         --subdir nights --out $O --save_samples; }
result hard "hard night: imagine levels 4,5 + rehearse"
