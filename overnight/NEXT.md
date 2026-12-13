# What to change next (written 2026-12-07, after the overnight run)

**Status, 2026-12-12: stage 1 was run and failed, so the plan stops there. Stages 2-4 are off; keep the
100k recipe.** See "Stage 1 outcome" below. The rest of this note is the original plan, kept for the record.
Time and cost are estimates from the 2026-12-07 pod timings.

## Stage 1 outcome (Vincent, Colab L4, branch `vincent/matched-prompt`)
Source: `results/colab_l4/COLAB_REPORT.md` and `results/colab_l4/stage1/results/*.json` on that branch.
The accuracy means below were recomputed from those result files. Training used `--matched_prompt`
(the 4-shot evaluation prefix), 3 seeds per row. Base on the same stack (`b0_colab`): dev 46.2, gsmdev
82.4, 45 dev problems with no answer.

| Training data | Solution tokens | Steps | dev | gsmdev | dev problems with no answer |
|---|---|---|---|---|---|
| Own greedy text | 80k | 29 | 46.4 | 85.5 | 23-36 |
| Own greedy text | 550k | 190 | 44.3 | 84.1 | 39-41 |
| Gold solutions | 80k | 22 | 41.7 | 77.7 | 83-112 |
| Gold solutions | 550k | 145 | 43.6 | 75.7 | 42-61 |

- Both predictions failed. Own-greedy text did not become harmless at the larger dose (-1.9 dev; the
  report gives -13 answered problems), and gold solutions did not beat base (-2.6 to -4.5 dev).
- Gold is worse than with the bare prompt: in November the gold LoRA roughly matched base on MATH-500
  (35.9 vs 35.4). Here it also costs 5 to 7 gsmdev points.
- So the prompt mismatch is not why fine-tuning damages the model. Matching the prompt does not make a
  larger dose safe, which was the condition for stages 2-4.

Open points:
- Unexplained: after 22 steps of gold training, about 100 dev problems end with no boxed answer while only
  about 50 hit the token cap. The per-example outputs are on Vincent's Drive, not in the repo.
- There is no bare-prompt arm at the same dose on the L4 stack, so the comparison with the bare prompt
  uses the pod's numbers (own-greedy text, 200k tokens: dev 44.6 vs 45.8).

Also on that branch:
- The 100k recipe replicates on the L4: MATH-500 38.0 (dreaming), 37.2 (format-only control), 37.3
  (self-labelled real MATH questions) vs 35.0 base; GSM8K about 74.4 for all three vs 72.6; MMLU unchanged.
- Qwen3-0.6B-Base is worse: dreaming at 100k drops GSM8K from 63.5 to 55.1 with MATH-500 flat (26.7 vs
  25.6); a 1M-token run falls to 22.2 and 49.3.

## Where we are
Best recipe (100k training tokens of vote-filtered dreams, 8 seeds, RTX 4090): MATH-500 38.3 vs 35.8,
full MATH test 40.4 vs 38.3, GSM8K 74.6 vs 71.8, MMLU unchanged. A control that ignores the votes gets
most of it (37.8 / 39.6 / 74.6). Details: `overnight/POD_REPORT.md` on branch `overnight-pod`, and
`overnight/REPORT.md` here.

## How much room there is
`python overnight/analysis/vote_split.py` (November results, B1 vote-of-8 vs B0 greedy):

| Set | Greedy right | Vote-of-8 right | Headroom |
|---|---|---|---|
| MATH-500, problems B0 answers (435) | 177 | 200 | +23 problems = +4.6 points |
| GSM8K (1,319) | 967 | 1,049 | +82 problems = +6.2 points |

Dreaming is meant to move this vote advantage into the greedy model. On the MATH-500 answered problems
it currently captures about +2.5 of the +23.

## Likely cause (hypothesis from the code; tested on 2026-12-12 and not supported)
Training and evaluation use different prompts.
- Training (`dreamlite/lora.py`, `encode`): a bare `Problem:\n…\n\nSolution:\n` prompt, then the solution.
- Evaluation and rehearsal (`dreamlite/data.py`, `math_prompt`): the fixed 4-shot prefix, then the same prompt.

Two results say the setup, not the dream data, is the problem:
- Gold solutions do not help: the gold LoRA (B2) scores 35.9 on MATH-500 vs 35.4 for base and loses
  2 to 14 answered problems per seed.
- Training on the model's own greedy text loses 9 answered dev problems. In a matched setup this should
  change almost nothing.

## Plan (stage 1 done and failed; stages 2-4 not run)

| Stage | What | Runs | Pod time | Cost at $0.89/h |
|---|---|---|---|---|
| 0 | Start pod, rebuild venv, code change, smoke test | - | 0.5 h | $0.45 |
| 1 | Matched-prompt controls: own-greedy text and gold solutions, 2 doses x 3 seeds each | 12 | 1.5 h | $1.35 |
| 2 | Matched-prompt dose curve: vote-filtered dreams vs format-only control, 4 doses x 3 seeds | 24 | 4 h | $3.55 |
| 3 | Sharper labels: re-vote about 5,000 big-night problems with 32 samples, train where greedy disagrees with a confident majority, 2 arms x 2 doses x 3 seeds | 12 | 2.75 h | $2.45 |
| 4 | Final test check: at most 3 configurations x 8 seeds, plus base | ~25 | 2.5 h | $2.25 |
| | **Total** | ~73 | **about 11 h** | **about $10** |

RunPod balance is $3.29. That covers stages 0 and 1 (2 h, $1.80) with margin, not stage 2. Stages 0-2
together are about 6 h and $5.35. The stopped pod's volume costs $0.003/h.

Basis for the estimates:
- Last night a job with train + merge + dev + gsmdev + MATH-500 + GSM8K + full MATH test took 5 min; a
  dev + gsmdev job took about 3 min.
- The 4-shot prefix makes each training sequence roughly 6 times longer (my guess from character
  counts: prefix about 600-700 tokens, a dream pair about 120). So I assume 7 min per run at small
  doses and 10 min at large ones.
- Rehearsing 15,110 problems with 8 samples took 60 min, so 5,000 problems with 32 samples is about 80 min.
- These could be off by a factor of 1.5 either way. Stage 1 is the one to trust least, because the
  training change is new.

### Stage 1: is the prompt mismatch the cause? (decides everything after)
Change `encode` so the training prompt is `math_prefix + Problem/Solution`, with the loss still only on
the solution. Then:
- Own-greedy text (null control) at 100k and about 700k tokens: should become harmless.
- Gold solutions (B2 data): should clearly beat base on dev.
- If both hold, the mismatch was the cause. If neither does, stop here and keep the 100k recipe.

Two things to get right:
- `--budget_tokens` counts prompt tokens too, so with the prefix the dose must be matched in solution
  tokens or optimizer steps, not in `budget_tokens`.
- `batch_tokens 3000` would hold about 4 examples per step with the prefix. Raise it and use
  `DREAMLITE_GRAD_CKPT=1`, or accumulate gradients, so each step sees about as many solutions as before.

### Stage 2: does a larger dose now help?
Rerun the dose curve (100k, 350k, 700k, 2.1M solution-token equivalents) for vote-filtered dreams against
the format-only control. The big night's samples are on the pod volume
(`/workspace/runs/overnight/nights/`), so no new generation is needed. Success: the vote arm beats the
control on dev and gsmdev by more than seed noise at some dose above 100k.

### Stage 3: sharper labels
Vote over 32 samples and keep problems where greedy disagrees with a confident majority. With 8 samples
this "fix" set did nothing (dev 46.5, answered -0.7), but an 8-sample majority of 5 is a weak label.

### Stage 4: final check
Same rule as last night: write the choice down first (dev and gsmdev only), then run the test sets with
8 seeds, paired against same-stack base and against the matched control.

## Not worth more runs under the current setup
Harder seed problems, a second night, target cleaning, longer targets, lower learning rate, half a pass.
All came back flat.

## For the write-up
The best recipe trains on 100k tokens, not the fixed 2.11M-token budget set as the fair-comparison rule.
Report both: the fixed-budget result (dreaming hurts) and the dev-selected dose (small gain, mostly format).
