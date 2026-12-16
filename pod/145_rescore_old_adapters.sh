# Optional: re-score job 130's OPSD adapters served beside the base instead of merged and rounded to bfloat16,
# to see how much of their old scores the rounding changed. New tags (<tag>_lora); the old results stay as they are.
# Without these scores job 140 cannot tell the rounding fix from the new training.
# Compare with c2_base from job 140 (same engine settings), so run it after 140 on the same pod.
# Not in queue/, so the worker does not run it on its own: to run it, move it to pod/queue/.
# Cost from job 130 (quiz + MATH test: 6.6 min per adapter): 6 adapters, 40 min, $0.60 at $0.89/hour; up to 52 min, $0.77,
# if vLLM with an adapter is 30% slower than with merged weights (not measured yet).
source /root/Dream-Lite/pod/lib.sh
export DREAMLITE_MAX_SEQS=512 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do
  for a in voted outvoted; do
    t=opsd_${a}_s$s
    step "rescore $t"; $PY -m dreamlite.quiz --adapter $O/adapters/$t.pt --tag ${t}_lora --mathtest --out $O
  done
done
step "all done"
