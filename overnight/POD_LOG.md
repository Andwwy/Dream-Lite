# Pod log (RTX 4090, bf16, vLLM 0.34.0; times UTC)

Runner: `pod/worker.sh` runs `/workspace/runs/overnight/queue/*.sh` in name order; helpers in `pod/lib.sh`
(`train_dev`, `sweep`, `filt`, `result`). Every run appends a line to `/workspace/runs/overnight/pod_results.jsonl`
(copied to `overnight/pod_results.jsonl`), with `<set>_split` = correct on problems b0_pod answered / left unanswered.

## 03:17 pod up; setup finished cleanly (SETUP_DONE, no errors); vLLM 0.34.0

## 03:22 reproduction
- b0_pod: dev 45.8 (Nov 45.2), gsmdev 83.0. Per example vs the November b0 dev outputs: 263/500 identical
  texts, 31 problems flip correctness, net +3; no-answer 43 (Nov 49). Greedy decoding is not bit-stable across
  vLLM/kernel versions: about 6% of dev problems flip from numerics alone.
- n1ep1 = the November night-1 one-pass adapter (dev 47.2 in Nov, the "dev-stopped" pick from 10 passes):
  dev 45.8 here, exactly b0_pod. Answered subset 225 vs b0 229 (-4), unanswered 4/43 (+4); gsmdev 84.8 (+1.8).
  Vs its own November outputs: 17 flips, net -7. So the November +2.0 dev gain was a max-over-10-checkpoints
  pick plus numerics noise; on this stack night-1 one-pass dreaming does nothing on dev.
- Consequence: every comparison here is paired against b0_pod on the same stack, and needs training seeds.
  Queued 015: night-1 1 pass, raw seeds 1-2, curated seeds 0-2 (a few minutes each).
