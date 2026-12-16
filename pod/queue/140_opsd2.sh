# OPSD rerun after the audit fixes (teacher = student prompt + one worked example, end-of-text kept, adapters
# scored beside the base, no bfloat16 merge). Same recipe as job 130. Three references for the same problems (teach6):
#   opsd2_voted     the teacher's example is a solution with the voted answer
#   opsd2_outvoted  a finished solution with another answer (control: does the vote matter?)
#   opsd2_other     a worked solution to a DIFFERENT problem, shown with its own problem (control: does a reference
#                   to this problem matter, or only one more worked example?)
# Order: the base first, then seed by seed with all three arms, rotating which arm goes first, so a job cut short
# leaves whole seeds of every arm; the base again at the end (c2_base_b) measures run-to-run noise.
# Estimate from job 130 (per OPSD arm 10 min training + 6.6 min quiz, 4.6 min per base quiz), plus about 5 min of tests and
# serving check: 2 h 40 min, $2.40 at $0.89/hour; up to 3 h, $2.70, if vLLM with an adapter is 30% slower (not measured yet).
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$O/nights/teach6
wc -l $D.voted.jsonl $D.outvoted.jsonl $D.other.jsonl

# The scoring and OPSD code must pass its CPU tests with this pod's library versions (sympy above all).
# CUDA hidden: the tests put a tiny model on the CPU.
step "CPU tests"
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_answers.py
CUDA_VISIBLE_DEVICES= DREAMLITE_DTYPE=float32 $PY tests/test_opsd.py

# vLLM with a separate rank-64 adapter must give the model training ran: clearly closer to it than the untrained
# model is (mean largest |log-prob difference| over the top 10 tokens, under half), else every score below is moot.
step "check serving"
$PY -m dreamlite.check_serving --adapter $O/adapters/opsd_voted_s0.pt | tee $O/results/140_check_serving.txt
awk '/^vllm vs train/ {v = $8} /^base vs train/ {b = $8}
     END {print "serving check: vllm vs train", v, "base vs train", b; exit !(v != "" && b != "" && v < b / 2)}' \
  $O/results/140_check_serving.txt

score() {     # <tag> [adapter]
  $PY -m dreamlite.quiz ${2:+--adapter $2} --tag $1 --mathtest --out $O
  step "done $1"
}
opsd() {      # <voted|outvoted|other> <seed>
  local t=opsd2_$1_s$2
  step "train $t"
  local args="--ref $D.$1.jsonl --tag $t --seed $2 --steps 10 --save_every 10 --clip 0 --lr 2e-5 --max_grad_norm 1.0 --out $O"
  $PY -m dreamlite.opsd $args --gen_batch 32 --micro_batch 2 \
    || { step "retry $t with less memory"; DREAMLITE_GRAD_CKPT=1 $PY -m dreamlite.opsd $args --gen_batch 16 --micro_batch 1; }
  score $t $O/adapters/$t.pt
}

step "base"; score c2_base
for s in 0 1 2; do
  case $s in 0) arms="voted outvoted other";; 1) arms="outvoted other voted";; 2) arms="other voted outvoted";; esac
  for a in $arms; do opsd $a $s; done
done
step "base again"; score c2_base_b
step "all done"
