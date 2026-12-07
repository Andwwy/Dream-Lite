# Overnight report: Colab T4 (fp16), Dream-Lite dreaming recipes

Night of 2026-12-06 to 12-07. Written by the night director agent; saved by the main session, which
checked every dev, gsmdev and "answered" number in the run table against `overnight/results.jsonl`.
The pod (RTX 4090) results are in `overnight/POD_LOG.md` on branch `overnight-pod`.

## Bottom line
- **No dreaming recipe beat `b0_t4` by a margin that holds up.**
- **No test-set number exists for any T4 fine-tune.** Colab refused a GPU ("usage limits") at about
  07:30 UTC, before the final check. The final-check choice was written in `LOG.md` before any test
  number existed, but it never ran.
- **Best candidate by dev:** rr1_57fm. Recipe: night-1 problems re-voted with seed 1, agreement 5-7 of 8,
  first 2 majority solutions, `curate --first_match`, 1 pass, lr 1e-4, rank 16.
  - dev **46.8 ± 1.4 vs 45.8 (+1.0)**, gsmdev **83.5 vs 83.4 (+0.1)**, 3 training seeds. The ± is the
    seed standard deviation, not a paired confidence interval.
  - Seeds gave 48.0, 47.2 and 45.2, so the seed-0 peak was luck.
- **The pod contradicts the one positive hint.** With 3 seeds each on the 4090, it finds the vote filter
  no better than a matched format-only control, and finds that damage grows with tokens trained.

## All T4 runs
Baseline `b0_t4`: dev 45.8 (229 of the 460 dev problems it answers are right, 0 of the 40 it leaves
unanswered), gsmdev 83.4.

Every run below is 1 pass, lr 1e-4, rank 16 unless noted. "Answered Δ" is the change in correct answers
on those 460 problems.

| run | seed | dev | answered Δ | unanswered right (of 40) | gsmdev | dev length (tokens) |
|---|---|---|---|---|---|---|
| n1 raw (night-1 pairs) | 0 | 45.6 | -3 | 2 | 83.6 | - |
| n1 raw, half a pass | 0 | 45.4 | -5 | 3 | 83.6 | - |
| n1 curated | 0 | 45.2 | -8 | 5 | 83.2 | - |
| rr1 format-only control (votes ignored) | 0 / 1 | 45.2 / 43.8 | -9 / -12 | 6 / 2 | 83.8 / 84.6 | 199 / 186 |
| rr1 vote 5-7, curated (rr1_57fm) | 0 / 1 / 2 | 48.0 / 47.2 / 45.2 | +7 / +3 / -6 | 4 / 4 / 3 | 82.8 / 83.2 / 84.4 | 192 / 193 / 188 |
| rr1_57fm, 2 longest majority solutions | 0 | 45.4 | -6 | 4 | 85.0 | 207 |
| rr1_57fm, lr 5e-5 | 0 | 46.2 | -1 | 3 | 83.2 | 186 |
| rr1_57fm, lr 2e-4 | 0 | lost (runtime disconnected) | | | | |

Other jobs:
- rr1 rehearse (1,671 night-1 problems with ≥3/8 agreement, seed 1, all samples saved): 574 kept at 5-7,
  118 unanimous, 979 with no majority.
- imagine diagnosis (540 prompts): 48% hit the 300-token cap.

## What helped, what did not
- **Possibly helped: the vote filter over the format-only control on the same rr1 samples.**
  - Gap: +2.3 dev (46.8 with 3 seeds vs 44.5 with 2 seeds) and about +16 answered problems.
  - This is not established: the seed spread is ±1.4 dev and -12 to +7 answered problems.
  - The pod's matched comparisons point the other way. At 200k tokens the vote filter scores 46.7
    against the control's 45.6, a gap within noise. At the full budget the vote set is worse than the
    control (43.0 vs 44.4).
- **Did not help (single seed each, all within noise or worse):**
  - half a pass
  - cleaned targets (`--first_match`)
  - longer targets: outputs got longer and gsmdev rose to 85.0, but dev was -2.6 against the same seed
  - lr 5e-5
- **Matches the pod:** night-1 dreaming at ≤1 pass does nothing on dev (45.2-45.6 against 45.8).
- **Cause of the imagine cut-offs:** 259 of 261 cut completions contain a blank line. In every one read
  (12), the model writes a complete problem, a blank line, a worked solution with no "Solution:" marker,
  then "### Problem 2:". No stop string fires. Fix it by stopping at the first blank line (the pod's
  `--stop_par`), not by raising the cap.

## Recommended recipe (best available, not a proven win)
```
python -m dreamlite.rehearse --tag rr1 --seed 1 --questions overnight/data/n1_agree3plus.jsonl --subdir nights --out $R --save_samples
python -m dreamlite.refilter $R/nights/rr1.samples.jsonl rr1_57.raw.jsonl --lo 5 --hi 7 --per_problem 2
python -m dreamlite.curate rr1_57.raw.jsonl rr1_57fm.jsonl --first_match
DREAMLITE_GRAD_CKPT=1 python -m dreamlite.train --data rr1_57fm.jsonl --tag X --epochs 1 --seed S   # lr 1e-4, rank 16
```
Given the pod's dose curve (best at 100k tokens: dev 47.3 ± 0.6), `--budget_tokens 100000` is probably
the better dose. The T4 never tested it; jobs 046/047 were queued for it.

## T4 timings
- vLLM fp16 generation: 452 output tok/s at k=8, 506 tok/s for imagine. That is about 15-18x slower
  than the 4090.
- Rehearsing 1,671 problems × 8 samples took 80 min.
- One training pass (200k tokens) takes 140-190 s, with gradient checkpointing.
- One job (train + merge + dev + gsmdev) takes 13-15 min.
- `b0_t4` on dev + gsmdev, including the model download, took 11.5 min.

## Infrastructure changes (on `overnight`)
- **T4 out-of-memory fix:** non-reentrant gradient checkpointing (`DREAMLITE_GRAD_CKPT=1` in lib.sh).
  Batches and updates are unchanged.
- `rehearse.py --save_samples`; new `refilter.py` with `--any_sample`, `--pick longest` and
  `--agree_with`; `imagine.py --save_raw` and `--levels`.
- imagine now deduplicates dreamed problems against dev.
- RESULT lines now include `<set>_split` (b0-answered vs unanswered) and `<set>_len` (mean output length).
- vLLM progress prints as full lines, so the heartbeat is readable.
- `curate --per_problem` now accepts values above 2.

## Not verified or not finished
- **Final test check never ran.** Queued but unrun, left in `colab/queue/` as a ready plan:
  - 030: `b0_t4` on math500,gsm8k
  - 041: rebuild the rr1 samples, which a recycled VM loses
  - 042-049: vote and format arms, seeds 0-2, with dev, gsmdev, math500 and gsm8k evaluated in the same
    job; plus a 100k-token pair
  `colab/STOP` must be deleted before reusing the worker.
- The rr1 samples and adapters lived only on the Colab disk and are probably gone.
- No paired bootstrap confidence intervals for the T4 numbers.
- No third set of votes was drawn to separate cleaner labels from target luck: whether rr1 is really
  better than the night-1 votes (n1fm: 45.2 on the T4, 46.2 over the pod's 3 seeds) is open.
- The last two `LOG.md` entries are stamped 07:40 and 07:45; the real times were about 07:27-07:30 UTC.
