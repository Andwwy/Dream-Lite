# Pod report: dreaming on Qwen3-1.7B-Base, RTX 4090 (bf16), night of 7 Dec 2026

> Commands and numbers below are as run on 2026-12-13, with the old scorer and merged adapters (commit f0efaf7 or earlier). Re-graded scores: results/overnight_pod/rescored.json; why: POD_LOG.md, "audit of the whole setup".

Everything ran on an RTX 4090 in bf16 with vLLM 0.34.0 and greedy decoding. The evaluation prompt, answer
extraction and equivalence check were not changed. Every comparison is paired against **b0_pod**, the base model
rerun on this same stack. Per-run records are in `overnight/pod_results.jsonl` (87 runs), the timestamped notes
in `overnight/POD_LOG.md`, and the raw results in `results/overnight_pod/` (per-example outputs and samples are
on the pod volume at `/workspace/runs/overnight/` and git-ignored locally).

**Answered / unanswered split.** "Answered Δ" is the change in correct answers on the problems where b0_pod
gives an answer, which measures reasoning. "Unanswered" counts correct answers on the problems where b0_pod never
gives a boxed answer; gains there mostly mean the model learned to finish with a box. On dev, B0 answers 457 of
500 problems.

## 1. Result in one paragraph
A very small dose of dreaming helps a little. The best recipe is 100k training tokens of curated, vote-filtered
dreams: about 33 optimizer steps, still inside the 30-step warmup. Over 8 seeds it scores:
- mathtest (5,000 problems): +2.1 [+1.2, +3.0] over same-stack B0
- GSM8K: +2.8 [+1.0, +4.7]
- MATH-500: +2.5 [-0.3, +5.3]
- MMLU: 64.0, unchanged

Most of this is not reasoning. On mathtest, 88 of the extra correct answers are on the 572 problems B0 never
answers, and only +17 [-26, +60] on the 4,428 it does. A matched format-only control gets most of the gain:
random answered samples of random dreamed problems, votes ignored, same 100k tokens. It reaches mathtest +1.4,
GSM8K +2.8 and MATH-500 +2.0. The recipe beats the control by 0.7 points on mathtest (t = 1.9 over seeds), which
is suggestive but not established. Every larger dose hurts, whatever the data.

## 2. Every configuration (dev and gsmdev, mean ± sd over seeds; b0_pod: dev 45.8, gsmdev 83.0)
| Config | Seeds | Tokens | dev | answered Δ (of 457) | unanswered (of 43) | gsmdev |
|---|---|---|---|---|---|---|
| November night-1 1-pass adapter (n1ep1) | 1 | ~200k | 45.8 | -4 | 4 | 84.8 |
| night 1, raw pairs, 1 pass | 3 | ~200k | 45.5 ± 0.6 | -6.0 | 4.3 | 83.6 |
| night 1, curated pairs, 1 pass | 3 | ~200k | 46.2 ± 0.9 | -4.3 | 6.3 | 82.9 |
| night 1, curated pairs, 100k tokens | 3 | 100k | 47.2 ± 0.3 | +2.3 | 4.7 | 84.2 |
| hard night (levels 4-5 seeds), 1 pass | 3 | ~140k | 46.4 ± 1.4 | -1.0 | 4.0 | 85.2 |
| hard, passes 2 / 3 (seed 0) | 1 | | 45.0 / 42.4 | -10 / -21 | 6 / 4 | 84.2 / 83.4 |
| hard, greedy targets ("low"), 1 pass | 3 | | 46.6 ± 0.9 | -0.3 | 4.3 | ~84 |
| hard, greedy-vs-majority disagreements only ("fix"), 1 pass | 2 | | 45.4 ± 1.1 | -6.5 | 4.5 | 83.7 |
| hard night 2 (`--stop_par`, 8k problems), 1 pass | 3 | | 45.1 ± 1.0 | -8.3 | 3.7 | 84.5 |
| big night 5-7, 50k tokens | 3 | 50k | 43.9 ± 0.6 | -13.7 | 4.0 | 83.7 |
| **big night 5-7, 100k tokens (chosen)** | 8 | 100k | **47.9 ± 1.7** | **+6.0** | 4.2 | **85.0** |
| big night 5-7, 200k tokens | 3 | 200k | 46.7 ± 1.7 | -1.0 | 5.3 | 83.8 |
| big night 5-7, 350k tokens | 3 | 350k | 44.9 ± 0.8 | -9.7 | 5.0 | 82.8 |
| big night 5-7, pass 1 | 3 | 703k | 45.3 ± 0.6 | -7.3 | 4.7 | 82.6 |
| big night 5-7, pass 2 | 3 | 1.41M | 44.1 ± 1.2 | -14.3 | 6.0 | 82.1 |
| big night 5-7, fixed budget (3.0 passes) | 3 | 2.11M | 43.0 ± 1.9 | -20.7 [-36, -6] | 6.7 | 80.9 |
| big night "fix" set, 1 pass | 3 | | 46.5 ± 0.8 | -0.7 | 4.3 | 84.9 |
| format-only control, 100k | 8 | 100k | 45.8 ± 0.8 | -4.6 | 4.5 | 83.8 |
| format-only control, 200k | 3 | 200k | 45.6 ± 0.7 | -5.7 | 4.7 | 84.1 |
| format-only control, pass 1 | 3 | 1.14M | 45.1 ± 0.7 | -8.0 | 4.3 | 84.1 |
| format-only control, fixed budget | 3 | 2.11M | 44.4 ± 0.4 | -10.7 | 3.7 | 81.9 |
| null control (model's own greedy text), 200k | 3 | 200k | 44.6 ± 0.5 | -9.0 | 3.0 | 83.3 |
| night 2 on top of hard57_ep1, passes 1 / 2 / 3 | 1 | | 43.2 / 44.6 / 45.0 | | | 83.0 / 82.0 / 82.4 |

Dev has about 2.2 points of standard error, and about 20 configurations were looked at. The chosen
configuration's first 3 seeds averaged 47.3; its 5 fresh seeds averaged 48.2, so the dev lead did replicate.

## 3. Final check (choice written in POD_LOG at 07:55, before any test number)
The choice: (1) the best config by dev + gsmdev; (2) its matched format-only control; (3) the runner-up, hard 1p.
Intervals are paired bootstraps over problems, with per-problem correctness averaged over seeds.
| Config | Seeds | MATH-500 | vs B0 | GSM8K | vs B0 | mathtest | vs B0 | mathtest answered Δ (of 4,428) | unanswered (of 572) | MMLU |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 (b0_pod) | 1 | 35.8 | | 71.8 | | 38.3 | | | | 64.0 |
| big night 5-7, 100k | 8 | 38.3 ± 1.5 | +2.5 [-0.3, +5.3] | 74.6 ± 0.6 | +2.8 [+1.0, +4.7] | 40.4 ± 1.1 | +2.1 [+1.2, +3.0] | +17 [-26, +60] | +88 | 64.0 ± 0.4 (+0.0 [-0.9, +0.9]) |
| format-only control, 100k | 8 | 37.8 ± 1.3 | +2.0 [-0.8, +4.7] | 74.6 ± 0.5 | +2.8 [+1.0, +4.7] | 39.6 ± 0.2 | +1.4 [+0.5, +2.3] | -21 [-63, +21] | +90 | not run |
| hard night, 1 pass | 3 | 37.7 ± 2.4 | +1.9 [-1.3, +5.1] | 73.9 | +2.1 [+0.2, +4.1] | not run | | | | not run |

**Recipe minus control:**
- mathtest +0.7: problem-bootstrap CI [+0.3, +1.1]; counting seed variance, ±0.38 (t = 1.9).
- MATH-500 +0.5: [-0.8, +1.8]; ±0.69 over seeds.
- GSM8K 0.0: [-0.6, +0.6].
- On dev, where the recipe was selected, +2.1 [+0.7, +3.5]; that number is biased by the selection.

On MATH-500, 10 of the 63 problems B0 never answers become correct, against +2.5 [-11, +16] on the 437 it answers.

## 4. What we learned
1. **Training dose is what matters, not repetition.** The hypothesis was that the damage comes from repeating a
   small set. It is wrong. With 4x more distinct dreams (2,256 kept problems), the 2.11M-token budget is 3.0
   passes instead of 10.6, and it damages just as much: dev 43.0, answered -20.7, gsmdev -2.1. Dev falls steadily
   from 100k tokens upward, whatever the data. Night-1 pairs at 100k tokens do about as well as big-night pairs
   (47.2 vs 47.9).
2. **The vote filter adds little beyond format.** At the full budget, unvetted random answered samples damage
   less than the 5-7-vote set (44.4 vs 43.0). At 100k tokens the filter's extra effect on the test sets is
   +0.7 mathtest at best (t = 1.9). Most of every gain here, on every set, comes from problems B0 never finishes.
3. **The answered subset is noisy, and biased against fine-tunes.**
   - A one-pass fine-tune flips 30-40 answered dev problems in each direction; seeds of one recipe range from -10 to +6.
   - Training on the model's own greedy text loses 9 answered problems. B0's single greedy run sits on the lucky
     side of problems the model gets right only some of the time, so any perturbation shows a small negative
     answered change.
   - Judge against a matched control with many seeds, not against B0 alone.
4. **The software stack shifted.** Between November and tonight, 31 of 500 dev problems flip right/wrong with
   greedy decoding.
   - The November night-1 one-pass adapter (dev 47.2 then) scores 45.8 here, exactly B0. Its +2.0 was a
     best-of-10-checkpoints pick plus numerics.
   - B0 GSM8K moved from 73.3 to 71.8.
   - Never compare across stacks without rerunning B0.
5. **Other negative results:**
   - Harder seeds (levels 4-5) keep fewer problems (10.9%). By my hand read of 20 kept problems, 20% are
     ill-posed and 60% still trivial. They give no dev gain; the gsmdev +2.2 did not repeat on a fresh hard night.
   - Night 2 (dream again with the night-1 model) adds nothing and gives back gsmdev.
   - Greedy text as the target ("low"), or training only on problems where greedy and the majority disagree
     ("fix"), does not remove the answered loss.
6. **Why imagine hits the 300-token cap.** The model writes a complete problem, a blank line, then an unmarked
   solution, so no stop string fires. `imagine.py --stop_par` (stop at the first blank line) raises the share of
   valid problems from 55% to 92% with 1.4% cut off. Kept problems from such a night are harder: only 10% are kept.

## 5. Recommended recipe (exact commands; pod paths)
```
python -m dreamlite.imagine  --tag big --seed 11 --n 16000 --save_raw --out $O        # (--stop_par: 1.7x fewer prompts)
split -n l/4 -d --additional-suffix=.jsonl $O/nights/big.problems.jsonl $O/nights/big_c
for c in 0 1 2 3; do python -m dreamlite.rehearse --tag big_c0$c --seed 1$c --questions $O/nights/big_c0$c.jsonl \
    --subdir nights --out $O --save_samples; done
cat $O/nights/big_c0?.samples.jsonl > $O/nights/big.samples.jsonl
python -m dreamlite.refilter $O/nights/big.samples.jsonl $O/nights/big.57.raw.jsonl --lo 5 --hi 7 --per_problem 0
python -m dreamlite.curate   $O/nights/big.57.raw.jsonl $O/nights/big.57.jsonl --first_match --per_problem 2
python -m dreamlite.train    --data $O/nights/big.57.jsonl --tag big57_100k_s0 --seed 0 --budget_tokens 100000 --out $O
python -m dreamlite.merge    --adapter $O/adapters/big57_100k_s0.pt --out /root/merged/big57_100k_s0
```
The other settings are the defaults: rank 16, alpha 32, lr 1e-4, warmup 30, batch 3,000 tokens.
Generation takes about 75 minutes on the 4090; training takes under 1 minute. Since 100k tokens of night-1 pairs
do nearly as well (dev 47.2), a 4,000-problem night is probably enough.

## 6. Unverified or not done
- The recipe's advantage over the format-only control is not established (t = 1.9 on mathtest, nothing on MATH-500 or GSM8K).
- The control's MMLU was not run.
- hard 1p was not run on mathtest.
- No bootstrap over seeds and problems jointly.
- Why 50k tokens is worse than both 100k and B0 is unexplained.
- Per-pass checkpoints of the full-budget runs were also scored; those numbers are in `pod_results.jsonl`.
- Code added on `overnight-pod`:
  - `pod/` (worker, lib, job scripts)
  - `dreamlite/greedy.py`
  - `dreamlite/report_pod.py`
  - `imagine.py --stop_par`
