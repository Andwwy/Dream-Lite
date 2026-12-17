# Does the untrained model gain as much from READING the step-by-step instruction as from being trained on it (job 150)?
# No training. prompt_next: worded for a model shown no reference; prompt_same: the teacher's exact line. 2 x 7 min, $0.21.
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in next same; do
  has prompt_$k mathtest || $PY -m dreamlite.quiz --step_line $k --tag prompt_$k --mathtest --out $O
  step "done prompt_$k"
done
step "all done"
