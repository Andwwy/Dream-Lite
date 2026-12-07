# Overnight run: how the Colab T4 loop works

Goal: make dreaming (self-generated problems, self-labelled by majority vote, LoRA) beat the base
model on MATH by a margin that survives a test-set check, without losing GSM8K accuracy.

## Fixed rules
- No gold answers or gold solutions in training. Real MATH-train questions are used only as
  few-shot seeds for imagining new problems.
- Selection uses `dev` (500 held-out MATH-train problems) and `gsmdev` (500 GSM8K-train problems).
  `math500`, `gsm8k`, `mathtest` and `mmlu` are test sets: run them only for the final few
  configurations chosen on dev, plus the base model on the same hardware.
- dev has 500 problems, so one run's accuracy has a standard error of about 2.2 points. A
  difference under about 2 points between two runs is noise until it repeats across training seeds.
- Every Colab number is fp16 on a T4. Compare only with `b0_t4` (base model on the T4), not with
  the bf16 RTX 4090 numbers in `results/`.

## The worker
One notebook cell runs `colab/worker.sh` forever. Each loop it runs `git pull`, then the first
`colab/queue/*.sh` (name order) that has no marker in `/content/runs/done/`, then prints that
job's `RESULT {json}` lines. A job's full log is `/content/runs/logs/<job>.log`; on failure the
last 25 lines are printed.

- Add work: commit a new `colab/queue/NNN_name.sh` and push to branch `overnight`.
- A job runs once. To retry, push it under a new name.
- Once a job's result is recorded in `overnight/results.jsonl`, `git mv` it to `colab/queue/done/`
  so a fresh Colab VM does not repeat it.
- Do not edit `colab/worker.sh` while it runs. Shared helpers live in `colab/lib.sh` (re-read by
  every job): `eval_model`, `train_dev`, `result`, `has`.
- Stop the worker: push an empty file `colab/STOP`.
- Colab disk is lost when the VM is recycled. Adapters, merged models and new dream nights live
  only there, so a job that needs an earlier job's files must be able to rebuild them.

## State on this side
- `overnight/results.jsonl`: one line per finished run (the RESULT json plus job name and commit).
- `overnight/LOG.md`: dated lab notes: what was queued and why, what came back, what it means.
- `overnight/analysis.md`: the data analyst's findings on the night-1 dreams.
- `overnight/REPORT.md`: written at the end.
