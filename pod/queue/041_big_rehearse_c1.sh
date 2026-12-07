# Rehearse chunk 1 of the big night (about 4,000 problems), every sample saved.
source /root/Dream-Lite/pod/lib.sh
has big_c01 rehearse || $PY -m dreamlite.rehearse --tag big_c01 --seed 11 --questions $O/nights/big_c01.jsonl --subdir nights --out $O --save_samples
result big_c01 "big night rehearse chunk 1"
