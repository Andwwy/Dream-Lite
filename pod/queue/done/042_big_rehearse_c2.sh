# Rehearse chunk 2 of the big night (about 4,000 problems), every sample saved.
source /root/Dream-Lite/pod/lib.sh
has big_c02 rehearse || $PY -m dreamlite.rehearse --tag big_c02 --seed 12 --questions $O/nights/big_c02.jsonl --subdir nights --out $O --save_samples
result big_c02 "big night rehearse chunk 2"
