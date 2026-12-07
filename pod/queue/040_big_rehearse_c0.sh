# Rehearse chunk 0 of the big night (about 4,000 problems), every sample saved.
source /root/Dream-Lite/pod/lib.sh
has big_c00 rehearse || $PY -m dreamlite.rehearse --tag big_c00 --seed 10 --questions $O/nights/big_c00.jsonl --subdir nights --out $O --save_samples
result big_c00 "big night rehearse chunk 0"
