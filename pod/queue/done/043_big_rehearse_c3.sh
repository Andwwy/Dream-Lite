# Rehearse chunk 3 of the big night (about 4,000 problems), every sample saved.
source /root/Dream-Lite/pod/lib.sh
has big_c03 rehearse || $PY -m dreamlite.rehearse --tag big_c03 --seed 13 --questions $O/nights/big_c03.jsonl --subdir nights --out $O --save_samples
result big_c03 "big night rehearse chunk 3"
