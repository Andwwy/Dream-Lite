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

## 03:35 why imagine hits the cap (seen in hard.raw.jsonl; the director's 007 covers it in depth)
- hard imagine (levels 4-5 seeds): 7,200 prompts -> 3,981 valid; 2,998 (42%) cut off at 300 tokens, 212 duplicates.
- Reading cut-off completions: the model writes a complete problem, then a blank line, then goes straight into a
  solution ("To find ...") with no "Solution" marker, so no stop string fires. The problem itself is fine.
- Also 30 of 3,981 kept hard problems (43 of 4,000 in night 1) carry a solution-like second paragraph
  ("Here are the solutions to the problems: ...") because a later "Problem:" stopped them after the junk.
- Added `imagine.py --stop_par` (stop at the first blank line). Not used for the big night, to keep that a
  one-variable comparison with night 1 (dropped completions do not change the kept distribution much).

## 03:47 hard night (seeds from MATH-train levels 4-5) generated
- imagine: 7,200 prompts -> 3,981 valid (42% cut off, 212 dup, 9 test overlap). rehearse (k=8, T=0.8): 434 kept
  (10.9%; night 1 14.9%), 868 pairs, 71 unanimous, 3,476 with no majority (agree <=4: 87%; night 1 ~82%).
  Mean output 239 tokens, 3.9% at the 1024 cap. 15 min generation + 3 min CPU filtering.
- Kept problems: median 127 chars (all dreamed 173; night-1 kept 121). The vote filter pulls back to short problems.
- My hand read of 20 random kept problems (seed 7):
  ill-posed 4/20 (#3 C(n,2)=255 has no integer n, majority "23"; #4 multiple choice where A and B are equal;
  #9 asks for two values; #14 b unconstrained); well-posed but majority wrong 1/20 (#8 product a3..a6 is
  1/(600*1200*2000*3000), majority 1/7200 = an offered choice); trivial (1-2 routine steps) 12/20;
  non-trivial and well-posed 4/20 (#2 sin(arccos x)=x, #5 nested piecewise, #11 recursion, #16 max area),
  plus #8 above with a wrong label. Also 1 has forum junk after the problem (#13).
  Versus night 1 (analyst, n=60: 10% ill-posed, 75% trivial): harder seeds give a little less trivia and
  about twice the ill-posed rate. The 5-7 band still keeps mostly easy problems.

## 04:00 night-1 seed floor (015) and hard-night training (025). b0_pod: dev 45.8 (229/457 answered, 0/43 unanswered), gsmdev 83.0
| run | dev | answered Δ | unanswered | gsmdev |
|---|---|---|---|---|
| n1 raw 1 pass, Nov seed 0 (n1ep1) | 45.8 | -4 | 4 | 84.8 |
| n1 raw 1 pass s1 / s2 | 44.8 / 45.8 | -9 / -5 | 4 / 5 | 82.2 / 83.8 |
| n1 curated 1 pass s0 / s1 / s2 | 47.0 / 46.4 / 45.2 | -2 / -3 / -8 | 8 / 6 / 5 | 82.4 / 83.2 / 83.0 |
| hard 5-7 curated, pass 1 / 2 / 3 (s0) | 44.8 / 45.0 / 42.4 | -9 / -10 / -21 | 4 / 6 / 4 | 86.4 / 84.2 / 83.4 |
- Night-1 dreaming at 1 pass: dev +0.4 (curated, 3 seeds) and -0.5 (raw, 3 seeds); every run loses 2-9 answered
  problems and gains 4-8 of the 43 unanswered. Curating targets helps only the format part (+1 to +4 more boxes).
- Hard seeds do not help; passes 2-3 hurt (-21 answered at pass 3). gsmdev 86.4 at pass 1 is one seed.
- Hypothesis for the steady loss on answered problems: the targets are T=0.8 samples, so SFT pushes greedy
  decoding toward the noisier sampling distribution. Test (035, `dreamlite/greedy.py`): same hard problems with
  (a) greedy solutions as targets where greedy agrees with the majority, (b) only problems where greedy and
  majority disagree (the cases where majority-of-8 beats greedy, the only place a label adds information).

## 04:35 greedy-target test (hard night) and how noisy the answered-subset number is
- hard fix (only the 99 problems where greedy != majority, 197 pairs; ~13 optimizer steps): dev 46.2 / 44.6
  (answered -3 / -10, s0/s1). hard low (greedy text as target where it agrees with the majority): 45.6 (-6).
  Neither removes the answered-subset loss, so T=0.8 sample noise is not its main cause.
- Churn (`flips`, dev answered problems, vs b0_pod): every 1-pass fine-tune flips 29-42 right->wrong and 21-34
  wrong->right; the net (-2 to -10) is the small difference of two large numbers. Even the 13-step hardfix run
  flips 55 problems. Across 11 runs the answered nets have mean about -6 and sd about 3, i.e. the same problems
  flip in every run: of b0_pod's correct answered problems, 30 are right in at most 5 of 11 fine-tunes; of its
  wrong ones, 23 are right in at least 6 of 11. b0_pod's single greedy draw sits on the lucky side of the shared
  marginal problems, so part of the steady -6 is regression to the mean that any perturbation would show.
  Consequence: answered Δ vs B0 is biased negative by a few problems; the fair test of "dreaming improves
  reasoning" is a matched format-only control trained the same way (bigany in 050), compared on the answered subset.

## 04:37 more seeds on the hard night: the answered-subset net is very seed-dependent
- hard57 1 pass seed 1: dev 47.4 (answered +6), gsmdev 84.8; hardlow seed 1: 47.2 (+4), 84.8; hardfix s1 44.6 (-10).
  So answered nets range -10..+6 across seeds of one recipe (seed 0 vs 1 of hard57: -9 vs +6). The "sd 3" above
  was too small; one-seed answered nets mean little. Hard night 1 pass, 2 seeds: dev 46.1, gsmdev 85.6 (+2.6).

## 05:22 big night generated (15,110 problems; 11,207 of 28,800 completions cut off, 2,438 duplicates)
- 4 rehearse chunks, 15 min each: 2,256 kept at 5-7 (14.9%, same rate as night 1), 463 unanimous.
- big.57 (curated, 2/problem): 4,512 pairs from 2,256 problems; curate trimmed 6,875 of 13,177 majority solutions.
- big.any = format-only control: 2,256 random problems with any answer (agree 1-8; 657 at agree 1, 618 at 2),
  one random answered sample each x2, curated: 4,496 pairs. Same amount of text, labels mostly unvetted.
- 050 trains both at the 2.11M-token budget (~2.6 passes), saving every pass (seed 0); 055 adds seeds 1, 2.

## 05:37 big night results (seed 0): the main hypothesis is refuted
| run (tokens) | dev | answered Δ (R->W / W->R) | unanswered | gsmdev |
|---|---|---|---|---|
| big57 pass 1 (703k) | 46.0 | -4 (38/34) | 5 | 83.4 |
| big57 pass 2 (1.41M) | 42.8 | -21 (46/25) | 6 | 81.8 |
| big57 pass 3 = budget (2.11M) | 40.8 | -30 (59/29) | 5 | 80.2 |
| bigany control pass 1 (1.14M) | 44.4 | -10 | 3 | 83.2 |
| bigany control budget (2.11M, 1.86 passes) | 44.4 | -11 | 4 | 81.6 |
- With 2,256 distinct problems (4x night 1) the fixed budget is 3.0 passes, not 10.6, and it still damages as
  much: dev 40.8 (night 1 full budget: 39.2 in Nov), -30 answered, gsmdev -2.8. By tokens seen, the dev curve
  tracks night 1's (night 1 Nov: 43.2 at ~0.6M, 41.0 at ~1.4M, 39.2 at 2.1M). Damage follows tokens trained,
  not repetition of a small set.
- The format-only control (random answered samples of random problems, labels unvetted, longer solutions)
  damages less at the same 2.11M tokens (44.4 vs 40.8). The vote-filtered set (easy problems, 212-char median
  targets vs 345) is the more harmful text at high dose. Losses concentrate at levels 2-4 (big57 budget: L2 -7,
  L3 -11, L4 -4); solutions get about 11% shorter (median 259 vs 292 chars on problems both answer).
- Queued: 055 (seeds 1-2 of both sweeps), 060 (night 2), 065 (dose curve 100k/200k/350k tokens x 3 seeds).

## 06:10 three-seed table (dev/gsmdev, paired bootstrap vs b0_pod, `python -m dreamlite.report_pod`)
| Config | Seeds | dev | vs B0 [95% CI] | answered Δ [CI] (of 457) | unanswered Δ (of 43) | gsmdev | vs B0 [95% CI] |
|---|---|---|---|---|---|---|---|
| B0 (b0_pod) | 1 | 45.8 | | | | 83.0 | |
| n1 raw 1p | 3 | 45.5 ± 0.6 | -0.3 [-3.2, +2.5] | -6.0 [-20, +8] | +4.3 | 83.6 ± 1.3 | +0.6 [-2.4, +3.6] |
| n1 curated 1p | 3 | 46.2 ± 0.9 | +0.4 [-2.6, +3.5] | -4.3 [-19, +10] | +6.3 | 82.9 ± 0.4 | -0.1 [-3.1, +2.9] |
| hard 1p | 2 | 46.1 ± 1.8 | +0.3 [-2.7, +3.3] | -1.5 [-16, +13] | +3.0 | 85.6 ± 1.1 | +2.6 [-0.3, +5.5] |
| hard low 1p | 2 | 46.4 ± 1.1 | +0.6 [-2.5, +3.8] | -1.0 [-16, +15] | +4.0 | 83.8 ± 1.4 | +0.8 [-2.4, +4.0] |
| hard fix 1p | 2 | 45.4 ± 1.1 | -0.4 [-3.2, +2.3] | -6.5 [-20, +7] | +4.5 | 83.7 ± 0.4 | +0.7 [-1.7, +3.1] |
| big57 pass 1 (703k tok) | 3 | 45.3 ± 0.6 | -0.5 [-3.4, +2.3] | -7.3 [-21, +6] | +4.7 | 82.6 ± 1.6 | -0.4 [-3.4, +2.5] |
| big57 pass 2 (1.41M) | 3 | 44.1 ± 1.2 | -1.7 [-4.7, +1.3] | -14.3 [-29, -0] | +6.0 | 82.1 ± 0.4 | -0.9 [-3.9, +2.1] |
| big57 budget (2.11M) | 3 | 43.0 ± 1.9 | -2.8 [-6.0, +0.4] | -20.7 [-36, -6] | +6.7 | 80.9 ± 1.6 | -2.1 [-5.1, +0.9] |
| bigany control pass 1 (1.14M) | 3 | 45.1 ± 0.7 | -0.7 [-3.3, +1.9] | -8.0 [-21, +4] | +4.3 | 84.1 ± 0.8 | +1.1 [-1.5, +3.8] |
| bigany control budget (2.11M) | 3 | 44.4 ± 0.4 | -1.4 [-4.4, +1.7] | -10.7 [-26, +4] | +3.7 | 81.9 ± 0.5 | -1.1 [-4.0, +1.7] |
- Seeds confirm: nothing at <= 1 pass differs from B0 on dev; damage grows with tokens; the vote-filtered big set
  is no better than the unvetted control at pass 1 and worse at the full budget (43.0 vs 44.4, answered -20.7 vs -10.7).
- Also: big57 seed 2 pass 3 (2.10M tokens) 43.0 vs final (2.12M, 1% more) 44.4: 1% more training moves dev 1.4.
- Night 2 started 06:07 from hard57_ep1 (best dev+gsmdev of the night-1-style runs: 44.8 + 86.4).
- Queued 075 (hard 1p seed 2), 080 (hard night 2: levels 4-5 + --stop_par, 8,000 problems, 1 pass x 3 seeds).

## 06:43 night 2 (from hard57_ep1: dev 44.8, gsmdev 86.4), seed 0
- imagine with the night-1 model: 14,400 prompts -> 10,186 valid; only 17% cut off (base model: 39-42%), but 12%
  duplicates (base: 8%): the fine-tuned model ends its problems but is less diverse.
- rehearse: 1,960 of 8,000 kept at 5-7 (24.5%, base 15%), 968 unanimous (12%, base 3%): the model is more
  self-consistent on its own problems. curate trimmed only 158 of 11,400 majority solutions (base: ~52%):
  night 1 taught it to stop after the box.
- Train on top of the merged night-1 model, budget T (3,919 pairs): dev by pass 43.2 / 44.6 / 45.0, final 41.6;
  gsmdev 83.0 / 82.0 / 82.4 / 81.2 (start model 86.4). Night 2 adds nothing over night 1 on dev and gives back
  the start model's gsmdev lead. One seed; not followed up (no lead to chase).

## 07:05 dose curve on the big-night pairs (065; 3 seeds each; 1 pass of big.57 = 703k tokens)
| tokens | dev | vs B0 [95% CI] | answered Δ [CI] | unanswered Δ | gsmdev | vs B0 |
|---|---|---|---|---|---|---|
| 100k (~33 steps, all inside the 30-step warmup) | 47.3 ± 0.6 | +1.5 [-1.5, +4.6] | +3.7 [-11, +19] | +4.0 | 85.2 ± 1.2 | +2.2 [-0.7, +5.1] |
| 200k | 46.7 ± 1.7 | +0.9 [-2.0, +3.7] | -1.0 [-15, +13] | +5.3 | 83.8 ± 1.4 | +0.8 |
| 350k | 44.9 ± 0.8 | -0.9 | -9.7 | +5.0 | 82.8 ± 0.5 | -0.2 |
| 703k (pass 1) | 45.3 ± 0.6 | -0.5 | -7.3 | +4.7 | 82.6 ± 1.6 | -0.4 |
| 1.41M | 44.1 ± 1.2 | -1.7 | -14.3 | +6.0 | 82.1 ± 0.4 | -0.9 |
| 2.11M | 43.0 ± 1.9 | -2.8 | -20.7 | +6.7 | 80.9 ± 1.6 | -2.1 |
| control 200k | 45.6 ± 0.7 | -0.2 | -5.7 | +4.7 | 84.1 ± 0.9 | +1.1 |
- A monotone dose-response: the less training the better, down to 100k tokens. 100k is the only setting with a
  positive answered net on 3 seeds, but it is one of ~15 configurations looked at, so its +1.5 dev is selection-
  biased and well inside noise. Queued 072: 5 more seeds at 100k, matched control at 100k, and 50k; 073: night-1
  pairs at 100k (diversity at equal low dose).

## 07:20-07:50 null control, fix set, 100k follow-up (072), night-1 at 100k (073), hard seed 2 (075)
| Config | Seeds | dev | vs B0 [95% CI] | answered Δ [CI] (of 457) | unanswered Δ (of 43) | gsmdev | vs B0 [95% CI] |
|---|---|---|---|---|---|---|---|
| big57 100k | 8 | 47.9 ± 1.7 | +2.1 [-0.8, +5.0] | +6.0 [-9, +20] | +4.2 | 85.0 ± 0.9 | +2.0 [-0.8, +4.8] |
| bigany 100k (matched format-only control) | 3 | 45.9 ± 1.1 | +0.1 [-2.7, +2.9] | -4.3 [-18, +9] | +4.7 | 83.4 ± 0.9 | +0.4 [-2.6, +3.4] |
| big57 50k | 3 | 43.9 ± 0.6 | -1.9 [-5.1, +1.2] | -13.7 [-29, +1] | +4.0 | 83.7 ± 0.9 | +0.7 |
| n1 curated 100k | 3 | 47.2 ± 0.3 | +1.4 [-1.5, +4.3] | +2.3 [-12, +16] | +4.7 | 84.2 ± 0.8 | +1.2 |
| hard 1p | 3 | 46.4 ± 1.4 | +0.6 [-2.3, +3.6] | -1.0 [-16, +13] | +4.0 | 85.2 ± 1.1 | +2.2 [-0.7, +5.0] |
| hard low 1p | 3 | 46.6 ± 0.9 | +0.8 | -0.3 | +4.3 | (s2 gsmdev pending) | |
| big fix 1p | 3 | 46.5 ± 0.8 | +0.7 | -0.7 | +4.3 | 84.9 ± 1.8 | +1.9 |
| big null 200k (own greedy text) | 3 | 44.6 ± 0.5 | -1.2 [-4.1, +1.7] | -9.0 [-23, +5] | +3.0 | 83.3 ± 2.0 | +0.3 |
- 100k tokens replicated on 5 fresh seeds (dev 49.4 / 48.2 / 47.2 / 50.8 / 45.2, mean 48.2; the first 3 were
  47.3), so the 3-seed lead was not only a selection artifact on dev. Matched control at 100k: 45.9 (-2.0 vs
  big57 100k, answered -10 vs big57). Night-1 pairs at 100k: 47.2, so the dose matters more than which night.
- The null control (training on the base model's own greedy text, 200k) loses 9 answered problems: a measured
  size for the "any perturbation" bias against B0 on the answered subset.
- Odd: 50k tokens (17 steps) is worse than both B0 and 100k (43.9). Not explained; the dev landscape at tiny
  doses is not smooth, which argues for checking on the test sets before believing 100k.

## 07:55 FINAL CHOICE (written before any test-set number; selection on dev + gsmdev only)
Criterion: highest mean dev + gsmdev over seeds (the same rule used to pick the night-2 start).
1. **big57 100k** (8 seeds, s0-s7): dev 47.9 + gsmdev 85.0 = 132.9. The single best: also mmlu and mathtest.
2. **bigany 100k**, its matched format-only control (3 seeds): required comparator for "beats format".
3. **hard 1p** (hard57_ep1, hard57_1p_s1, hard57_1p_s2): 46.4 + 85.2 = 131.6, narrowly ahead of n1 curated
   100k (131.4) and big fix 1p (131.4); chosen by the rule, not by preference.
Test sets: B0 rerun on this stack (math500, gsm8k, mathtest, mmlu); all chosen models math500 + gsm8k; best also
mathtest + mmlu; the control also mathtest at the end if time allows (tighter paired test vs the control).

## 08:52 hard night 2 (080: levels 4-5 seeds, --stop_par, 8,000 problems); final check started
- `--stop_par` works: 14,400 prompts -> 13,247 valid (92%; without it 55%), 1.4% cut off, mean completion 73 tokens.
- rehearse: only 815 of 8,000 kept (10.2%), 7,067 with no majority: problems that used to be cut off are harder
  or worse posed. 43 min of generation (longer solutions).
- 1 pass, 3 seeds: dev 44.8 / 46.2 / 44.2 (mean 45.1), gsmdev 85.0 / 83.4 / 85.2 (84.5). No gain; the hard-night
  gsmdev lead does not carry over to fresh hard dreams. hard low 1p seed 2 finished too (in pod_results).
- 090_final started 08:52 with the choice written at 07:55.

## 10:22 final check results (090 + 095; choice fixed at 07:55; B0 rerun on this stack)
B0 on this stack: MATH-500 35.8 (Nov 35.4), GSM8K 71.8 (Nov 73.3), mathtest 38.26 (Nov 38.7), MMLU 64.0 (Nov 64.0).
The control got seeds 3-7 after the first look (095) so that recipe and control are both 8 seeds; no new selection.
| Config | Seeds | math500 | vs B0 [95% CI] | answered Δ | unanswered Δ | gsm8k | vs B0 [95% CI] | mathtest | vs B0 [95% CI] | answered Δ | unanswered Δ | mmlu | vs B0 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 (b0_pod) | 1 | 35.8 |  |  |  | 71.8 |  | 38.3 |  |  |  | 64.0 |  |
| big57 100k (chosen) | 8 | 38.3 ± 1.5 | +2.5 [-0.3, +5.3] | +2.5 [-11, +16] of 437 | +9.9 of 63 | 74.6 ± 0.6 | +2.8 [+1.0, +4.7] | 40.4 ± 1.1 | +2.1 [+1.2, +3.0] | +17.0 [-26, +60] of 4428 | +88.1 of 572 | 64.0 ± 0.4 | +0.0 [-0.9, +0.9] |
| bigany 100k (format-only control) | 8 | 37.8 ± 1.3 | +2.0 [-0.8, +4.7] | +1.2 [-12, +14] of 437 | +8.9 of 63 | 74.6 ± 0.5 | +2.8 [+1.0, +4.7] | 39.6 ± 0.2 | +1.4 [+0.5, +2.3] | -20.9 [-63, +21] of 4428 | +89.8 of 572 | - | - |
| hard 1p | 3 | 37.7 ± 2.4 | +1.9 [-1.3, +5.1] | -0.7 [-15, +14] of 437 | +10.3 of 63 | 73.9 ± 0.0 | +2.1 [+0.2, +4.1] | - | - | - | - | - | - |

Paired difference from control (seed-averaged per-problem correctness, 95% bootstrap CI):

| Config | math500 vs control | gsm8k vs control | mathtest vs control | mmlu vs control |
|---|---|---|---|---|
| big57 100k (chosen) | +0.5 [-0.8, +1.8] | -0.0 [-0.6, +0.6] | +0.7 [+0.3, +1.1] | - |
| bigany 100k (format-only control) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | - |
| hard 1p | -0.1 [-2.0, +1.8] | -0.7 [-1.5, +0.1] | - | - |

- The chosen recipe beats B0 on every math/GSM test set: mathtest +2.1 [+1.2, +3.0], GSM8K +2.8 [+1.0, +4.7],
  MATH-500 +2.5 [-0.3, +5.3]; MMLU unchanged (64.0). But the matched format-only control gets most of it:
  mathtest +1.4, GSM8K +2.8 (identical), MATH-500 +2.0.
- Where the gain sits (mathtest, 5,000 problems): +88 of the 572 problems B0 never answers vs +17 [-26, +60] of the
  4,428 it answers. About 84% of the gain is learning to finish with a box; the answered change is +0.4% and
  not distinguishable from 0. The control: +90 unanswered, -21 answered.
- Recipe vs control: mathtest +0.7 (problem-bootstrap CI [+0.3, +1.1]), but the recipe's seeds vary much more
  (mathtest sd 1.07 vs 0.24 for the control). Counting seed variance (8 vs 8 seeds) the difference is
  +0.72 ± 0.38 (t = 1.9), MATH-500 +0.45 ± 0.69. So the vote filter's extra effect is suggestive, not established.

## 2026-12-13 03:35 finishing-targeted set (written before any result)
- Why: on mathtest the 100k recipe's gain is mostly finishing (+88 of the 572 problems B0 never answers, +17 of
  the 4,428 it answers). No answer is mostly random per run (55 problems unanswered in all 8 seeds, 1,118 in
  some), and falling back to another seed when a run gives no answer would lift 40.4 to 41.9, so about +1.5 is
  the ceiling for better finishing. More dose does not lower dev no-answers (43 base, 25-30 from 50k to 350k).
- Config (one, fixed now): `big.run` = the 2,207 big-night problems where base greedy gave no answer, each with
  up to 2 random finished samples of the model's own, votes ignored (`overnight/build_run_set.py`, then
  `curate --first_match --per_problem 2`): 4,347 pairs, median solution 464 chars (recipe 212, control 345).
  Training as the recipe: 100k tokens, lr 1e-4, rank 16, seeds 0-7. Job `pod/queue/100_run_seeds.sh`.
- Comparison (fixed now): against big57_100k (recipe) and bigany_100k (control), 8 seeds each, on mathtest,
  MATH-500, GSM8K, dev, gsmdev. Test sets are run directly because this is one pre-specified configuration.
- Counts as a success only if mathtest no-answers fall clearly below both arms (432 and 431) AND mathtest
  accuracy is at least the recipe's 40.4, with GSM8K not below 74.0.
- Expectation: at most +1 point on mathtest over the control (39.6); it may give nothing, because a finished
  answer on these problems is right only about 24% of the time.
- Stack check first: base re-run on dev and compared with the stored 2026-12-07 outputs (`STACK` line).

## 2026-12-13 04:50 finishing-targeted set: failed the criteria written above
Pod ran 03:53-04:49 UTC (same vLLM 0.34.0 / torch 2.14.0+cu130 / transformers 5.22.2), stopped, EXITED.
8 seeds each, mean ± sd over seeds (`python overnight/noise_check.py`, `python overnight/finish_stats.py`):

| Arm | mathtest | mathtest no answer | MATH-500 | GSM8K | dev | gsmdev |
|---|---|---|---|---|---|---|
| recipe (big57_100k) | 40.36 ± 1.05 | 432 | 38.27 | 74.61 | 47.85 | 85.00 |
| control (bigany_100k) | 39.64 ± 0.25 | 431 | 37.83 | 74.62 | 45.77 | 83.78 |
| finishing-targeted (bigrun_100k) | 38.96 ± 0.87 | 413 | 37.58 | 74.35 | 45.88 | 83.72 |

- No-answers fell by only about 19 of 5,000 (413 vs 431-432), and accuracy is 0.7 below the control and 1.4 below
  the recipe. Both criteria fail. Training on finished samples of the problems where greedy runs away does not
  strengthen finishing; it is slightly worse than random finished samples.

## 2026-12-13 04:50 run-to-run noise: the same weights do not give the same answers twice
Same weights, same versions, same pod, evaluated on 2026-12-07 and again today (job 101):

| Model | dev | gsmdev | MATH-500 | GSM8K | mathtest | outcomes that flip |
|---|---|---|---|---|---|---|
| base | 45.8 -> 46.8 | 83.0 -> 80.0 | 35.8 -> 35.4 | 71.8 -> 72.6 | 38.3 -> 38.7 | 5.4-6.6% |
| recipe seed 0 | 47.6 -> 48.0 | 86.0 -> 86.0 | 39.6 -> 40.4 | 74.8 -> 75.3 | 41.5 -> 41.0 | 2.0-5.6% |
| control seed 0 | 46.6 -> 46.8 | 84.2 -> 84.8 | 39.2 -> 38.4 | 74.8 -> 74.8 | 39.5 -> 40.0 | 3.4-5.2% |

- About half of the output texts differ between two runs of identical weights (2,398 of 5,000 on mathtest for
  base), and 5-6% of right/wrong outcomes flip. Greedy decoding through vLLM is not reproducible here.
- So one run's accuracy carries noise of roughly ±0.35 on mathtest, ±0.65 on GSM8K and ±1.1 on a 500-problem
  set (from the flip counts), before any training-seed variance. Every "vs B0" number in this log used a single
  base run. With the two base runs averaged (mathtest 38.5, GSM8K 72.2), the recipe's gain is about +1.9 on
  mathtest and +2.4 on GSM8K instead of +2.1 and +2.8. It still holds.
- The base gsmdev drop (83.0 -> 80.0, 21 right-to-wrong against 6 the other way) is larger than the flip count
  alone predicts and is unexplained.
