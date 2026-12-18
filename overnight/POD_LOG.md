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

## 2026-12-16 winner/loser pair training, round 1 (written before any result)
- Why: our runs so far trained on winners only (Huang et al.). IRPO (2404.19733, Fig. 2a) reports that this also
  raises the losing solutions. ScPO (2411.04109) trains on winner/loser pairs chosen by vote, without labels.
- Data (`dreamlite.pairs build`, saved big-night samples, no new generation): 15,035 dreamed problems; 10,914 have
  no answer with 4 of 8 votes, 463 are unanimous, 338 have no usable finished loser, 22 are ties. 3,298 pairs:
  2,998 train, 300 held out. Losers that only restate the winner in another notation are not used.
- Arms, 3 seeds each, same pairs, weights, batch order and steps: `win` (winner term only), `pair` (ScPO loss,
  beta 0.5, alpha 1), `rand` (as pair, roles swapped in a random half). LoRA r16, lr 1e-4, one pass; scored after
  ~640 pairs (`_a`) and after all pairs (`_b`).
- Quiz: 500 dev problems, gold labels, average of 3 sampled tries (T=0.8). No test set is touched.
- Continue to round 2 only if `pair` beats both `win` and `rand` by at least 1.5 points at the better of the two
  doses. With 3 seeds, differences under about 1.5 points are within noise.
- Expectation: a small gain over `win` (ScPO's own round-1 MATH gap over winners-only was 0.6 points).

### Result, 2026-12-16 09:10 UTC: did not pass at the full pass
Temporary pod (id removed) (same 4090, price and volume; the usual host was full), 57 min, $0.84. Numbers:
`python overnight/pairs_stats.py`. Full pass, 3 seeds, mean ± sd; base is one run.

| Arm | quiz (3 tries, T=0.8) | per seed | quiz no answer | greedy | per seed |
|---|---|---|---|---|---|
| base | 33.2 | | 9.7% | 46.0 | |
| win | 39.2 ± 0.7 | 38.7 40.0 38.8 | 2.9% | 45.6 ± 1.1 | 44.4 45.8 46.6 |
| pair | 38.6 ± 4.9 | 40.0 42.6 33.1 | 10.7% | 43.1 ± 7.0 | 44.4 49.4 35.6 |
| rand | 32.0 ± 2.3 | 34.3 31.8 29.7 | 11.8% | 43.9 ± 1.6 | 45.2 44.4 42.2 |

- pair - win = -0.6 (+1.3, +2.6, -5.7): the rule (beat both by 1.5) fails. pair - rand = +6.6 on the quiz (all three
  seeds), but -0.8 in greedy.
- Only one of the nine ~640-pair checkpoints was scored before the time limit (pair seed 0: 39.3, greedy 45.8).
- Held-out pairs, change in log-probability (winner / loser; share where the winner gained more):
  win +14.1 / +13.7 (52%), pair +7.6 / +0.9 (78%), rand +4.9 / +4.4 (53%). This reproduces IRPO Fig. 2a on our model:
  training on winners only raises losers about as much.
- The 3-try quiz at T=0.8 rewards being less random: win gains 6.0 on it and -0.4 in greedy. Read both scores.
- Seed 2 of `pair` broke (greedy: 83 problems lost, 31 gained against base; 14% no answer, often stopping without a
  box). Likely cause, not tested: our steps are noisier and larger than ScPO's (about 6 pairs per step and a constant
  lr, against 16 pairs and a decaying lr). `rand` also drifts down, as noisy updates would.

## 2026-12-16 steadier pair training (job 120; written before any result)
- Cause looked for in job 110: a step was one length-sorted batch under 3,000 tokens, so its size ran from 1 pair (long
  ones; about 70 of 528 steps, estimated from text length) to 29, and every step counted the same. One long pair could
  move the model as much as 29 short ones.
- Change: each step averages 16 random pairs (187 steps) and the learning rate (peak 1e-4, 20 warmup steps) decays to
  zero on a cosine. Same 2,980 pairs, one pass, loss, seeds 0-2 and quiz. Arms: `pair` and `win`.
- Stable if every `pair` seed is at least 44.0 in greedy (base 46.0) and the sd of its quiz over seeds is under 2
  (job 110: 35.6 worst, sd 4.9). Only then run several cycles.
- Expected `pair` - `win` after one cycle: about +0.6 (ScPO, MATH, round 1), which 3 seeds cannot show. This run tests
  stability, not whether pairs win.

### Result, 2026-12-16 13:20 UTC: not stable enough (both parts of the rule fail)
Temporary pod (id removed) (US-IL-1, no volume; EU-RO-1 was full), 36 min, $0.50. `win` seed 2 was trained but not
scored (time limit). `python overnight/pairs_stats.py steady`, `python overnight/lenient_score.py`.

| Arm | quiz | per seed | quiz no answer | greedy | per seed |
|---|---|---|---|---|---|
| base | 33.2 | | 9.7% | 46.0 | |
| win (2 seeds) | 39.4 ± 0.3 | 39.7 39.2 | 1.7% | 45.0 ± 0.8 | 45.6 44.4 |
| pair | 37.5 ± 2.2 | 37.9 39.5 35.1 | 11.1% | 44.2 ± 2.8 | 47.0 44.2 41.4 |

- Steadier than job 110 (quiz sd 4.9 -> 2.2, greedy sd 7.0 -> 2.8), but the worst greedy seed is 41.4 (needed 44.0).
- Held-out change, winner / loser: pair +5.4 / +0.2, win +14.3 / +13.5. Same picture as job 110.
- Where `pair` loses: it still ends without a box as often as the base model (11.1% against 9.7%), while `win` learns to
  box (1.7%). Likely cause: we only allow losers that end with a box, so every winner and loser shares that ending and the
  pair loss has nothing to teach about it.
- Also accepting a final answer stated without a box, for every model: base 34.5 / 46.4 (quiz / greedy), win 39.4 / 45.0,
  pair 39.3 / 45.3. So the remaining gap to `win` is formatting, and no arm beats the base model in greedy after one cycle.

## 2026-12-16 how much the vote knows that greedy does not (saved outputs, no GPU)
`python overnight/vote_headroom.py ../Dream-Lite/results/baselines/outputs`, `python overnight/vote_teaches.py`. Untrained model.

| Set | greedy | one sample | vote of 3 | vote of 8 | vote of 8 - greedy |
|---|---|---|---|---|---|
| MATH-500 | 35.4 | 28.0 | 33.8 | 43.4 | +8.0 [+4.0, +12.0] |
| GSM8K test | 73.3 | 60.6 | 68.8 | 79.5 | +6.2 [+4.2, +8.5] |
| quiz (held out of MATH train) | 46.0 | 33.2 | 38.8 | not run | |

- The vote does know more than greedy on both test sets, so "no headroom" does not explain our flat greedy scores.
- On MATH train (7,000 problems, B3) the vote of 8 scores about 47.3, close to greedy on the quiz (46.0). Different
  problems, so only indicative. The quiz comes from MATH train; whether the model saw that split in pretraining is untested.
- Where the vote has 4-7 of 8 and wins over greedy: MATH-500 34 problems fixed, 5 broken; GSM8K 78 fixed, 15 broken.
- In 2,322 of our 3,298 pairs (70%) greedy already gives the vote's answer; 782 (24%) differ, 194 (6%) have no greedy
  answer. Only the last two groups can change a greedy answer. The loser in our pairs is the rarest answer, not
  the one greedy gives.
- Tried before, winners only on problems where greedy and vote differ (`big fix 1p`): dev +0.7, gsmdev +1.9, within noise.
  Not tried: pairs there with the model's own greedy solution as the loser.

## 2026-12-16 sets for comparing ways to consolidate voted dreams (built, not run)
- `python -m dreamlite.teachable results/overnight_pod/nights/big.greedy.jsonl results/overnight_pod/nights/teach5
  --min_votes 5 --held 45`. Saved samples only, no new generation, no gold answers.
- Teachable = the vote is clear and the greedy answer is missing or different. With 4+ votes: 1,042 of 15,035 problems,
  but 60% of them have exactly 4 votes. The sets use 5+ votes, the rule in our proposal (2026-11-22): 415 problems, 370 after dropping unclear answers
  (9) and problems without a usable finished solution of both kinds (36); 325 train, 45 held out.
- Same 325 problems in the same order: `teach5.voted` (OPSD reference with the voted answer), `teach5.outvoted`
  (reference with another answer), `teach5.random` (any finished solution), `teach5.train` (winner = the voted
  solution, loser = the greedy solution, 61 of them without an answer, 27 cut off at the token limit).
- `random` is a weak control: 233 of its 325 references (72%) give the voted answer anyway. Use `outvoted` as the main one.
- Checks: no 13-word overlap with the quiz problems or the full MATH test set, no copy of a training problem, at least one box in
  every reference (corrected 2026-12-16: 12 voted and 16 outvoted have 2 or more), none of the outvoted or greedy answers equals the voted one. Both trainers load the files (tiny model, CPU;
  OPSD from origin/chengming/opsd 4477732). Read by hand, 8 pairs: the voted answer is right in 6, two problems are broken.
- OPSD at 10 steps of 32 uses 320 problems, so 325 is one pass with nothing to spare.
- Differs between the methods: OPSD trains in the 4-shot test prompt, `pairs` in the bare prompt.
- Plan, fixed now: gold OPSD's recipe (clip 0, lr 2e-5, grad-norm cap 1.0, 10 steps), seeds 0-2, `voted` against `outvoted`;
  `pairs` on the same problems, seeds 0-2. Scores: the quiz and MATH test, greedy; gains split by whether base answered.
  Success: `voted` beats both base and `outvoted` by 2+ points on average, and beats `outvoted` in every seed.
- Correction, same day, before any run: the 5+ rule was first picked here by looking at gold answers of MATH-500 and GSM8K
  test (vote right 17/27 and 34/60 at 4 votes, 18/22 and 47/53 at 5+), and MATH-500 was also to be the score. That lets the
  test set choose the training data. The rule stays, because the proposal fixed it before any of these results. The score
  changes: success is judged on the 4,500 MATH test problems outside MATH-500. MATH-500 is reported but decides nothing. Those 4,500
  were scored for earlier recipes, so they are not untouched, but they did not choose anything in these sets.
- What the sets can show: only whether confident votes (5-7 of 8) teach, not whether voting helps in general. At 5+ votes the
  outvoted reference is usually wrong, so `voted` - `outvoted` mixes "right answers help" with "wrong ones hurt". `voted`
  against base decides whether dreaming helps.

## 2026-12-16 job 130: OPSD on voted dreams against the outvoted control and pairs. Rule FAILED.
Pod (id removed) (4090, EU-RO-1 volume), 119 min, $1.78, stopped. 3 seeds each, base re-scored in the same job.
`python overnight/consolidate_stats.py` (written before any score existed), `python overnight/consolidate_why.py` (after).

| greedy | MATH 4,500 (decides) | MATH-500 | no answer (4,500) | quiz 3 tries | quiz greedy |
|---|---|---|---|---|---|
| base | 38.6 | 35.6 | 11.4% | 31.8 | 47.2 |
| OPSD voted | 42.9 ± 0.8 (+4.4 [+3.1, +5.6]) | 42.6 | 19.7% | 38.5 | 47.1 |
| OPSD outvoted | 42.0 ± 0.7 (+3.5 [+2.2, +4.7]) | 41.5 | 20.6% | 38.2 | 48.5 |
| pairs | 38.8 ± 0.6 (+0.2 [-0.7, +1.2]) | 37.5 | 8.0% | 30.9 | 46.0 |

- Rule: beats base by 2+ yes; beats outvoted by 2+ NO (+0.9 [+0.3, +1.6], seeds +1.0 +1.0 +0.7); in every seed yes.
- About 80% of the gain is there when the teacher is shown a solution that lost the vote. The vote adds about 1 point.
- What OPSD changed: solutions twice as long (median 125 -> 264 tokens). When it answers it is right more often (43.6 -> 53.5;
  on the 2,545 problems base and all OPSD runs answered, 52.3 -> 62.1, outvoted 61.1), and it more often runs out
  of room (7.9 -> 13.0%) or stops without a box (3.6 -> 6.9%). Level 1 falls (74.9 -> 72.5), levels 3-5 rise.
- Suspected cause (not tested): the teacher prompt says "Now write your own step-by-step solution", so the model learns that
  instruction, whatever the reference says. Gold OPSD on MATH-500 (42.4, one seed) is no higher than voted (42.6) or outvoted (41.5).
- Greedy on the quiz does not move (47.2 -> 47.1) although the test gains 4.4. The quiz comes from MATH train, where base scores
  much higher than on test; unexplained.
- Missing controls: (1) untrained model with the same step-by-step sentence in its prompt, no training; (2) OPSD with that
  sentence and no reference. Without them the gain cannot be credited to dreaming.
- Are voted and outvoted references about equally often right, so that the runs had to match? No. 40 random problems of the 325 were solved
  by Claude before seeing either answer (seed 7): 9 have no single clear answer; on the other 31 the voted answer is right 28 times and
  the outvoted one 0 times. Real test problems picked by the same rule: voted 59 of 68, outvoted about 3 of 68. So a gap of about 90 points
  in reference correctness changed the MATH score by 0.9.

## 2026-12-16 next job, fixed before running (not run): what is OPSD's gain made of?
**Dropped, never run**: the audit below replaced it with job 140 (`dreamlite/unvoted.py` and `nights/unvoted.jsonl` are gone).
- `unvoted`: 325 random problems out of all 15,110 dreamed ones, each with one random finished attempt, no voting at any step
  (`dreamlite/unvoted.py`, `nights/unvoted.jsonl`). 67% of them have at most 3 of 8 votes. 30 solved by Claude before seeing the
  model's answers: 15 have no single clear answer; on the other 15 the reference is right 3 times. 14 of the 325 references have more than one box.
- `noref`: OPSD on the same 325 voted problems, the teacher gets only the instruction, no solution.
- `prompt`: untrained model with the teacher's instruction in its prompt, no training.
- Seeds 0-2 for both OPSD runs, same recipe, scoring and 4,500 problems as job 130; compare with untrained 38.6, voted 42.9, outvoted 42.0.
- Not run: a random attempt on the same 325 problems (`teach5.random`). 72% of those are the voted answer, so it should land
  between 42.0 and 42.9, too close to tell apart with 3 seeds.
- Reading: `unvoted` beats untrained by 2+ and is within 1 point of voted -> voting is not needed for this gain. `unvoted` 2+ below
  voted -> picking problems by votes matters, even though the reference's answer hardly does.
- Prompt check: "step-by-step" appears only in the OPSD teacher prompt (opsd.py line 46). Greedy, the 8-sample votes, dream solving and the quiz
  all use the same 4-shot prompt, whose examples are short worked solutions; the first method trains on the bare problem. So the gain of
  voting over greedy (MATH-500 35.4 -> 43.4) is not a prompt effect. OPSD's gain is confounded by that sentence.

## 2026-12-16 audit of the whole setup: what was wrong, what changed
Ten independent checks of prompts, trainer, dreams, sets, scoring, statistics, first method, leaks, design and jobs.
Commit f0efaf7 holds everything exactly as run. No new training yet: the effect of the fixes is NOT known.

**Wrong, and fixed**
- *Teacher prompt* (`opsd.py`). Only the teacher was told "Now write your own step-by-step solution ...", under a
  "Reference solution:" header. Both OPSD arms took on the same new style (blank lines per answer 0.14 -> 3.3 voted,
  3.0 outvoted). Now: the student's own prompt plus one worked example, nothing else.
- *Stopping* (`opsd.py`). The student's own end-of-text token was stripped as padding (168 of 240 logged attempts), so
  the decision to stop was never trained. Kept now.
- *Rounding* (`lora.merge`, deleted). Adapters were added into bfloat16 weights before testing; a change the size of
  OPSD's is partly rounded away. How much is not measured on the real model (simulation: about half). Adapters are now
  served beside the base (`--adapter`); `check_serving` measures it first thing in job 140.
- *Scorer* (`answers.py`). "The final answer is $\boxed{6}$" was not read as 6 (OPSD writes this, others hardly ever), and
  a list equalled its first item ("1" = "1,2,10"). Second pass: mixed numbers were read as products (6 1/2 = 3), matrices compared
  as strings, "440 cm^2" became 440^2. Left: "5,-6" does not match "(5,-6)" (12 untrained rows of 15,000, 0 voted).
- *Votes* (`rehearse.py`, `data.MATH_STOP`). Unfinished attempts voted; after some problems the model re-solved the 4
  prompt examples and their answers were counted. `revote.py` re-voted the saved dreams without a GPU (`big2`).
- *Dreamed problems* (`imagine.py`). Texts holding their own answer or a second problem passed; the copy check missed
  4,500 of the 5,000 MATH test problems.
- *References* (`curate.py`, `teachable.py`). 7 of 325 outvoted solutions gave the voted answer first and then ran on.
- *First method's control* (`refilter.py`). "Vote ignored" used other, shakier problems (2.8 votes on average, against 5.9), so
  its gap to voted is not the vote alone.
- *Ranges* (`consolidate_stats.py`). They counted luck in the problems only, not in the seeds.

**Job 130 re-graded** (`consolidate_stats.py --dir results/overnight_pod/outputs_rescored`), MATH 4,500:

| | accuracy | against untrained (3 runs) |
|---|---|---|
| untrained | 38.9 | |
| OPSD voted | 43.9 | +5.0 [+3.4, +6.6] |
| OPSD outvoted | 42.7 | +3.9 [+2.1, +5.6] |
| pairs | 38.8 | -0.0 [-1.2, +1.2] |

Voted minus outvoted, paired by seed: +1.2 [+0.5, +1.8] (+1.1, +1.0, +1.3). The three seeds agree more closely than scoring noise alone
would allow on average, so the true range is somewhat wider, about +0.2 to +2.0. The rule (2+) still FAILS. Not seen on the quiz:
+0.2 [-1.6, +2.0] with 3 tries, -1.2 [-3.5, +1.1] greedy. These runs still carry the old teacher prompt, stopping and rounding.
First method: voted minus vote-ignored +0.8 [-0.2, +1.7], not established.

**Corrections to the entries above**
- "When it answers it is right more often (43.6 -> 53.5)" compared different problems. On the 3,986 the untrained model
  answered: 43.6 -> 47.4 voted, 46.2 outvoted. "Level 1 falls" shrinks after re-grading: 74.7 -> 74.1 voted, 72.5 outvoted (437 problems).
- Greedy quiz gains are smaller than on the test: voted +1.5 [-2.7, +5.7], outvoted +2.7 [-2.0, +7.3], one untrained run. OPSD breaks
  22-29% of right answers and fixes 21-29% of wrong ones on both; the untrained model starts at 47 on the quiz and 39 on the test, so
  on the quiz the two nearly cancel. The quiz comes from MATH train.
- The untrained model scores 41.5 on the 4,500 (41.4 on all 5,000) with the Minerva examples instead of ours: part of any gain over
  our untrained score is what a better prompt gives for free.
- Pairs trained for one pass over 325 pairs (the paper: 10), so "+0" says little about the method.

**Second audit** (ten more checks, of the fixes). No fix had to be undone. Corrected since:
- Job 140 looked for the sets in the wrong folder and would have failed at the first training run; the test that should have seen it made its own copy.
- Its serving check compared two engines whose rounding differs by about as much as the adapter changes. It now compares the
  adapter's effect within each engine (slope 1 = fully applied; the job stops outside 0.5-1.5).
- Finished jobs sat in `pod/queue/`, where the worker would have run them again over the old adapters. They are in `pod/queue/done/`.
- A restarted job 140 skips finished runs; its low-memory retry keeps the generation batch, so a seed's arms still draw the same attempts.
- 99 bugs planted on purpose: the tests caught 74. New tests cover the missed ones that could spoil job 140 (seeds that do not differ,
  arms paired with the wrong seed, the PASS/FAIL line, missing stop strings, the loss per token).
- The 85 dreamed problems dropped for MATH-test overlap share stock wording (13 words in a row); they are not copies.

**Next: job 140** (written, not run; about 2 h 40 min, $2.40). Sets teach6, 325 problems (278 also in job 130's set): voted, outvoted,
and `other` = the teacher sees a solved DIFFERENT problem. One outvoted reference still equals the voted answer (tan 20 = cot 70).
Run `pod/145_rescore_old_adapters.sh` with it (about $0.60): job 130's adapters served the new way.

Rule unchanged: on the 4,500, voted beats untrained by 2+ and outvoted by 2+, and outvoted in every seed.

Reading, fixed now. A gap is *seen* when its 95% range (`consolidate_stats.py`) excludes 0; otherwise *not seen*, reported with the
range, never as "equal": 3 seeds show a gap of about 1.1 between arms, and about 2.2 against the untrained model, 4 times in 5.

| gap | what it measures |
|---|---|
| voted - outvoted | whether the reference has the answer the vote chose |
| mean(voted, outvoted) - other | a solution to this problem, right or wrong, over any worked example |
| other - untrained | what is left: one more example, stopping at the box |
| job 145 - job 130's scores | the rounding lost by merging, with training unchanged |

- The vote also picks the problems (5-7 of 8 agree) in every arm. Voted - outvoted says whether the reference's ANSWER matters, not
  whether voting does.
- `other` cannot copy from its reference, so it may simply change less. Compare the loss at step 1 across arms
  (`logs/*.steps.jsonl`) before reading its score. `answer_match` in its log means nothing.
- A smaller gain than job 130's has several possible causes (instruction, stopping, sets). Job 145 separates only the rounding.

## 2026-12-16 jobs 140 and 145: the gain does not survive the clean setup
Both finished without errors, 169 min, about $2.50; pod stopped. MATH 4,500, greedy, seeds 0-2, two untrained runs (39.4, 39.3).
Numbers: the `consolidate_stats.py` command in its header, and `overnight/analysis/job140_numbers.py` (run from the repo root with `overnight/` on PYTHONPATH).

| | accuracy | against untrained | no answer | median characters |
|---|---|---|---|---|
| untrained | 39.3 | | 11.6% | 305 |
| voted (140) | 39.7 | +0.4 [-0.5, +1.3] | 12.9% | 310 |
| outvoted (140) | 39.0 | -0.3 [-1.3, +0.6] | 14.2% | 315 |
| other (140) | 40.4 | +1.0 [+0.1, +2.0] | 10.8% | 320 |
| voted, job 130's models (145) | 45.0 | +5.6 [+2.8, +8.4] | 20.6% | 845 |
| outvoted, job 130's models (145) | 44.7 | +5.3 [+2.1, +8.5] | 21.1% | 825 |

(The last two columns are over all 5,000.)

**Rule: FAIL.** Voted beats untrained by 0.4 (needed 2) and outvoted by 0.7 (needed 2); ahead of outvoted in every seed (+0.5, +0.5, +1.1).

Gaps, by the reading fixed before the run:
- voted - outvoted +0.7 [-0.0, +1.5]: not seen. Job 130's models served the new way: +0.3 [-0.4, +1.0], not seen either (it was +1.2 merged).
- mean(voted, outvoted) - other -1.0 [-2.0, -0.0]: seen, and negative. A solution to the same problem did no better than any worked example.
- other - untrained +1.0 [+0.1, +2.0]: seen, barely. Its loss at step 1 is about 5 times smaller (0.006-0.009 against 0.033-0.043), so it
  mostly changes less; not evidence that it is a method.
- job 145 - job 130: voted +1.1 [-0.6, +2.7], not seen; outvoted +1.9 [+0.2, +3.7], seen. The untrained model also scored 0.5 higher in
  this session. The way of testing does not explain the lost gain: served the new way, the old models gain as much as before.

Quiz: voted -1.6 [-3.7, +0.4] with 3 tries, -2.7 [-5.2, -0.1] greedy; outvoted -2.6 [-5.4, +0.1] and -4.8 [-7.5, -2.1]. No gain there, if anything a loss.

What changed between the two trainings: the teacher's "step-by-step" instruction, the trained stop token, and 47 of 325 problems. The old models write
answers 2.7 times as long; the new ones are as short as the untrained model's. The instruction is the likely cause, NOT proven: the instruction
and the stop token were changed together. Separating them takes one more arm (the new setup with only the instruction put back, 3 seeds).

**Next: job 150** (about 1 h, $0.90). Job 140's voted arm with only the old instruction put back in the teacher's prompt (`--step_line`), seeds 0-2.
Reading, fixed before the run, MATH 4,500, against `opsd2_voted` (paired by seed) and the untrained runs of job 140:
- above `opsd2_voted` (range excludes 0): the instruction itself raises the score. How much of the old +5.6 it explains is its own gain over untrained.
- not seen: the old gain came from something else that changed (the stop token, the "Reference solution:" header, 47 of 325 problems).
- Answer length and blank lines are read with it: the claim is that the line teaches a longer style.

**Job 160** (about 40 min, $0.55), asked for by Andwwy: the same setup, references mixed by vote share (218 voted, 107 outvoted), no line.
Reading, fixed before the run: both kinds pull the student, so it should land between voted (39.7) and outvoted (39.0). It helps only if it
beats untrained with a range that excludes 0. It is not ScPO's or IRPO's use of both, which pushes away from the loser.

**Job 170** (about 3 h 15 min, $3), asked for by Andwwy: do pairs need the papers' training length? `p10_pair` = ScPO's loss, 10 passes over 2,771 pairs
(`pairs2`, rebuilt from the corrected votes), 16 pairs a step, cosine decay; `p10_win` = the same on winners alone. Seeds 0-2.
Reading, fixed before the run, MATH 4,500, final checkpoint only, untrained runs of job 140:
- pair - untrained: range excludes 0 and is positive -> dreaming with votes and pairs helps. ScPO's round 1 on MATH: +2.9 (from 14.5, an 8B model).
- pair - win: whether the loser adds anything. ScPO's round 1: +0.6, which 3 seeds cannot show; only a gap of about 1.1 or more would be seen.
- Not the same as ScPO: LoRA, a 1.7B model, all pairs generated, finished losers only, lr 2e-5 (an estimate), no epoch chosen on labels, one round.
- Trained on the bare problem, tested with the 4 examples in front, as in jobs 110-130.
- lr, votes and passes all changed since job 120, so a difference from job 120 does not say which one did it.

### Job 150 result, 2026-12-17: the instruction makes the gain
MATH 4,500, seeds 0-2. Only the instruction differs between the first two rows.

| | accuracy | against untrained (39.3) | no answer | median characters |
|---|---|---|---|---|
| voted, instruction put back | 43.7 (42.2, 44.8, 44.2) | +4.4 [+1.9, +6.9] | 23.3% | 883 |
| voted, no instruction (140) | 39.7 | +0.4 [-0.5, +1.3] | 12.9% | 310 |
| voted, job 130's models (145) | 45.0 | +5.6 [+2.8, +8.4] | 20.6% | 845 |

- With - without: +4.0 [+1.4, +6.6] (+2.5, +5.2, +4.4): seen. Quiz with 3 tries +8.6 [+5.3, +11.8], greedy +4.6 [+0.7, +8.5].
- Against job 130's models: -1.2 [-4.4, +1.9], not seen. No sign that the stop token, the header or the 47 new problems mattered.
- Same first attempts, step-1 loss 0.070 against 0.041. The student's answers grow from 163 to about 300 tokens by step 5.
- Not tested: whether the untrained model gains as much from just reading the instruction in its own prompt.

**Job 165** (about 14 min, $0.21), asked for by Andwwy: the untrained model with the instruction in its own prompt, no training. `prompt_next` is worded
for a model shown no reference, `prompt_same` is the teacher's exact line. Run between two arms of job 170.
Reading, fixed before the run, MATH 4,500: prompt - untrained excludes 0 -> the instruction alone helps, and job 150 distilled a prompt. Then the next
question is whether the vote is needed at all (teacher = instruction only). If it does not help, the gain needs the reference as well.

### Job 160 result, 2026-12-17: the mix lands between its parts and helps nobody
MATH 4,500: mix 39.6 (39.2, 39.8, 39.8), +0.2 [-0.8, +1.3] against untrained; voted - mix +0.1 [-0.6, +0.9]. Quiz -2.2 [-4.7, +0.4] (3 tries), -2.3 [-4.8, +0.3] (greedy).

### Job 165 result, 2026-12-17: reading the instruction gives the whole gain, without training
| | MATH 4,500 | against untrained | no answer | median characters |
|---|---|---|---|---|
| untrained | 39.3 | | 11.6% | 305 |
| untrained + instruction in the prompt, `next` | 43.9 | +4.6 [+3.3, +5.8] | 10.2% | 446 |
| same, the teacher's exact line, `same` | 43.4 | +4.1 [+2.8, +5.4] | 13.2% | 491 |
| trained with voted reference + instruction (150), not prompted | 43.7 | +4.4 [+1.9, +6.9] | 23.3% | 883 |

- Trained - `next`: -0.2 [-2.7, +2.3], not seen. Job 150 (and job 130) is consistent with having distilled the instruction, nothing more.
- Quiz with 3 tries: `next` +7.5 [+4.9, +10.1], trained +6.9. Quiz greedy: `next` +2.4 [-1.1, +5.9], not seen.
- MATH-500: `next` 43.2 with one answer; the untrained vote of 8 was 43.4 (older run).
- The trained models overshoot: twice as long as the prompted model and twice as many answers missing.
- Not tested: a teacher that reads only the instruction, with no reference. No run so far shows the reference is unnecessary in training.

### Job 170 result, 2026-12-17: pairs at the papers' length help a little, winners alone do not
Finished without errors, pod stopped 12:52 UTC. MATH 4,500, seeds 0-2. Numbers: `consolidate_stats.py --arms 'voted=p10_pair_s{}_b' 'win=p10_win_s{}_b' --base c2_base,c2_base_b`
and `overnight/analysis/job170_numbers.py`.

| | accuracy | against untrained (39.3) | no answer | median characters |
|---|---|---|---|---|
| pairs, 10 passes | 40.9 (40.9, 40.8, 41.0) | +1.6 [+0.5, +2.7] | 5.6% | 268 |
| winners alone, 10 passes | 38.5 (38.1, 39.0, 38.3) | -0.9 [-2.1, +0.4] | 4.4% | 253 |
| untrained | 39.3 | | 11.4% | 305 |

By the reading fixed before the run:
- pair - untrained excludes 0: dreaming with votes and pairs helps. It is not the first gain without the instruction: the first method
  (winners only, 100k tokens, 8 seeds) also gained, +1.8 [+0.6, +3.0] on these problems, tested the old way (merged adapters).
- pair - win +2.5 [+1.3, +3.7] (+2.8, +1.9, +2.7): seen. Pushing away from the outvoted answer is what makes the difference.
- Against job 120's pairs (`t_pair`, one pass at lr 1e-4): +2.1 [+0.9, +3.3]. lr, votes and passes all changed, so which one did it is unknown.

What the gain is made of (looked at afterwards, not part of the rule):
- Where the untrained model gives an answer (3,842 problems): pairs -0.8 [-2.0, +0.5], winners -3.8 [-5.2, -2.4]. Where it gives none (658): +15.2 and +16.0.
  So the gain is finishing more answers, not solving better. Both arms learn to finish; pairs avoid most of the damage winners alone do.
- Quiz with 3 tries: pairs +10.0 [+7.3, +12.8], winners +8.0 [+5.5, +10.5]. Quiz greedy: -0.9 [-4.5, +2.6] and -3.5 [-7.2, +0.2]. The quiz gain is in sampled answers only.
- Held-out pairs: winner preferred 75% (pairs), 71% (winners), 69% before. The winner's log-probability rises by 11, the loser's by 2 (pairs) or 6.5 (winners).
- Still below the untrained model that reads the instruction (43.9): -3.0 [-4.3, -1.7].

## 2026-12-17 job 180: is the voted solution needed at all? (written before any result)
Asked for by Andwwy. `opsd2_lineonly`: job 150 with the reference removed. The teacher reads only the step-by-step line (`next`), which is exactly
the prompt that gave the untrained model 43.9 (job 165). Same 325 problems, seeds, recipe and scoring. About 1 h with setup, $0.90.
Reading, fixed before the run, MATH 4,500, greedy:
- line only - untrained: range excludes 0 and is positive -> the line can be trained in with no solution and no answer vote in the loss.
- line only - job 150 (paired by seed): excludes 0 and is negative -> the voted solution adds something on top of the line. Not seen -> no sign that
  it is needed; with 3 seeds and job 150's spread (42.2 to 44.8) a gap under about 2.5 cannot be ruled out.
- line only - `prompt_next`: how much of the prompt's effect training kept.
- No answer and length are read with it: does the overshoot (23%, 883 characters) come from the reference or from the training?
- The 325 problems were picked by the vote. This run does not show that unpicked dreams would do as well.

Result (MATH 4,500, greedy; seeds 0, 1, 2):
| | accuracy | against untrained (39.3) | no answer | median characters |
|---|---|---|---|---|
| line only | 43.3 (43.3, 41.6, 44.8) | +3.9 [+0.7, +7.1] | 10.2% | 413 |
| untrained, line in the prompt | 43.9 | | 10.3% | 446 |

By the reading fixed before the run:
- line only - untrained excludes 0: the line can be trained in with no solution and no vote in the loss.
- line only - job 150: -0.5 [-5.3, +4.4]. Not seen: no sign that the voted solution is needed.
- line only - `prompt_next`: -0.7 [-3.9, +2.6]. Most of the prompt's effect is kept; how much exactly is open, since the seeds spread by 3 points.
- The overshoot is gone (10% without an answer, not 23%): it came from the reference, not from the training.
- Quiz, 3 tries: 37.1 against 33.3 untrained (+3.9 [+0.5, +7.2]) and 40.8 prompted.

Seed 2 ran twice. The first try died while saving its model because the network volume (30 GB) was full; nothing of it was scored. The rerun used the
same command and seed and saved to the pod's own disk. Its adapter was not kept.

Decision (Andwwy, 2026-12-17): job 150 (voted solution and line) got the line by accident and is not a designed combination. It stays out of RESULTS.md and the
paper. Next: the line only, no votes, on the 14,572 dreams, up to 3 dream cycles, on Google Cloud Run (`dreamlite/cycles.py`, `pod/gcp_job.sh`).

## 2026-12-17 final run, Google Cloud: dream cycles of step-by-step training (written before any result)
Asked for by Andwwy. Claim under test: the untrained model solves more when told to think step by step (39.3 -> 43.9, job 165). Can it learn to do
that untold, by practising on problems it dreamed up, with no correct answers and no votes?
- Cycle 1: the 14,572 problems already dreamed (4 of 14,576 dropped for overlap with the test). Later cycles: the model so far dreams new ones.
- Training: OPSD, line only, recipe of job 180. The teacher is the model the cycle started from, with the line; the student never sees the line.
- Quiz every 8 steps (256 problems): 500 held-out MATH-train problems, 3 tries averaged. A cycle stops after 1,000 problems without a better quiz, or at
  6,400. Its best model is kept if it beats the best quiz so far; otherwise the cycle is dropped and the next one starts from the same model
  with new dreams. Up to 3 cycles. Seeds 0-5 (0-2 in us-central1, 3-5 in europe-west4). Hard stop 18:30 EST.
Reading, fixed before the run (MATH 4,500, greedy, `interval()` across seeds and problems):
- Main: cycle 1's chosen model - untrained. Excludes 0 and positive -> step-by-step reasoning can be trained in by dreaming alone.
- Cycle 2's chosen model - cycle 1's, paired by seed. Excludes 0 and positive -> a second cycle adds something. Not seen -> we say so; with 6 seeds a gain
  under about 1.5-2 points can be missed. A cycle being "kept" is not evidence: the best of many noisy quizzes beats the old best by luck 35-57% of the time.
- Either one against the untrained model told to think step by step (43.9): shows whether training passes what the prompt gives.
- If cycle 2 does help, this run cannot say whether the new dreams and teacher did it or just more training.
- MATH test is scored at every quiz but chooses nothing. Wording: "checkpoint chosen by the best quiz on 500 held-out MATH-train problems".
- A seed cut off by the hard stop counts with the model it had chosen by then, and is named in the table.
Trial 1 (13:44, 1 GPU) reproduced the untrained scores (quiz 33.3, prompted 41.0) and found two faults, both fixed before the run: the training's memory changed
while the quiz was measuring free memory, which stopped the quiz (now each has a fixed part of the card); and Hugging Face refused a request (now
everything is downloaded once). Trial 2 (14:07) found that 8 answers per backward pass need over 38 GB; now 4 (job 180 used 2, 14 GB). Same loss either way.
Trial 3 (14:14) passed end to end: training beside a whole quiz, dreaming with the trained model (115 written, 99 usable), training on from that model.
Full run started 14:23 (seeds 0-2, us-central1, gpu-test-vk745) and 14:36 (seeds 3-5, europe-west4, dream-eu-kqg6m); seeds 0-2 were started once trial 3 had
trained beside a quiz, before its cycle-2 steps were checked. Read with `overnight/cycles_stats.py`, written before any quiz result of these runs.
16:25, read from the logs while running (not the final table). Cycle 1 levelled off at quiz 39-40. Cycle 2 went to quiz 47-52 within 256 problems in all 5 seeds that had
a score. The jump looked too large, so it was checked: MATH 5,000 agrees (seed 2: 38.9 untrained, 45.1 cycle 1, 55.7 cycle 2 at 768 problems; seed 5: 57.3 at 256), answers
without a result are unchanged (576 -> 535), no correct answers enter the training, and dreams sharing 13 words with a test or quiz problem are dropped. Answers get longer
(mean tokens 223 -> 302 -> 457). The cycle-1 models told to think step by step already score 52.2-55.5 on MATH 5,000 (untrained with the line: 43.8), so cycle 2 had
a much stronger teacher. Still to do: read the answers themselves once the files are here. Quiz tries share one random seed across problems, so single tries move by several points.
17:20, from the logs. Cycle 2 levelled off at quiz 47-50 and was kept in the 3 seeds that have ended it (1, 2, 5). Told to think step by step, the cycle-2 models score
lower on MATH 5,000 than without the line (seed 5: 48.1 against 57.3; seed 2: 52.8 against 55.7; seed 1: 48.3), so cycle 3 starts with a teacher that is no better than
its student. Expectation written before cycle 3 has a score: it will not beat cycle 2 and will be dropped.
18:40, from the logs after both executions ended (all 6 seeds `=== RUN OK`; the last line at 18:18, since `cycles.py` stops 15 minutes before the hard stop).
Cycle 2 was kept in all 6 seeds. Chosen model, quiz / MATH 5,000 (greedy): s0 c2_k56 48.67 / 53.18; s1 c2_k16 48.13 / 54.18; s2 c2_k24 50.4 / 55.74;
s3 c2_k48 49.4 / 55.02; s4 c2_k24 49.4 / 55.88; s5 c2_k8 52.0 / 57.28. Mean MATH 55.2 (untrained 38.9, untrained with the line 43.8, cycle 1 about 45).
Cycle 3 ran in 5 seeds (seed 0 ended cycle 2 at 18:11 and never started it). By the rule it was kept in 3: s1 c3_k8 quiz 48.87 (from 48.13), s2 c3_k40 50.93
(from 50.4), s5 c3_k24 52.4 (from 52.0); seeds 3 and 4 were cut off by the stop with nothing better. The expectation written at 17:20 ("dropped") was wrong by the rule.
But the quiz gains are 0.4-0.7 points, the size the pre-run note says a best-of-many quiz wins by luck, and the measures that choose nothing fell:
MATH 5,000 s1 54.18 -> 48.9, s2 55.74 -> 52.6, s5 57.28 -> 49.96; greedy quiz 60.8 -> 54.0, 62.0 -> 57.0, 64.8 -> 58.6. So cycle 3 made the models worse on
the test while the sampled quiz stayed level. Why the sampled quiz and the greedy scores part ways in cycle 3 is not known yet; to check in the answers (length, cut-off answers).
Packing for the copy to the Mac: gpu-test-6b9fn (18:36), 1 task, writes `dl_results.tgz` (results, logs, dreams, outputs of the chosen models) and `dl_models.tar`
(15 chosen adapters) to the bucket.
19:00, final table (`cycles_stats.py --dir results/gcp`, MATH 4,500, 6 seeds). Untrained 39.2; with the line 43.8 (+4.6 [+3.3, +5.8]); after cycle 1 45.3
(+6.1 [+4.9, +7.2]; against the line in the prompt +1.5 [+0.5, +2.5]); after cycle 2 55.2 (+16.0 [+14.2, +17.7]); cycle 2 - cycle 1 paired +9.9 [+8.4, +11.4],
per seed 8.1, 8.6, 10.7, 10.3, 10.6, 11.2; cycle 3 - cycle 2 over the 5 seeds that began it -3.1 [-7.1, +0.9], per seed -5.5, -2.6, 0, 0, -7.3.
Both readings fixed before the run came out "seen": cycle 1 against untrained, and cycle 2 against cycle 1.
Each model against the teacher it learned from: cycle 1 +1.5 [+0.5, +2.5]; cycle 2 against the cycle-1 model with the line (54.5) +0.7 [-0.2, +1.6]; cycle 3 (3 seeds)
against the cycle-2 model with the line (49.9) +0.6 [-1.3, +2.5]. The line adds +9.2 [+7.6, +10.8] to the cycle-1 model and takes 5.7 [-7.9, -3.4] from the cycle-2 model.
Answers read (seed 5): cycle-2 answers are complete worked solutions in sentences, about twice as long; 1,179 problems went wrong -> right and 262 right -> wrong
against untrained; gains at every level. No sign of a scoring fault: one boxed answer per output in 4,400+ of 5,000, no run-on into further problems (8 outputs contain
"Problem:"). In cycle 3 some outputs list the steps to take and stop without solving (seed 5: 172 ended without a boxed answer, 17 in cycle 2), but most of
the loss is wrong answers (483 of the 700 problems lost). 10% of outputs hit the 1,024-token limit after cycle 2 (8% untrained).
Copied to the Mac: results, logs, dreams and the outputs of the chosen models in `results/gcp/` (262 MB); the 15 chosen adapters (279 MB each) in
`~/dream-lite-models/adapters/`, outside the repo. The bucket still holds everything (43 GB of adapters). Cost of the whole Google run: to be read from billing.

## 2026-12-17 19:10, test-set evaluation with a long answer limit (written before any result)
Asked for by Andwwy after the final table: 10% of the cycle-2 answers hit the 1,024-token limit, so the score may be held down; and does the gain show
outside MATH? `dreamlite/longeval.py` (`MODE=long` in `pod/gcp_job.sh`), one greedy answer per problem with a 4,096-token limit, each also scored as if cut
at 1,024 and 2,048 tokens. Models: untrained, and the chosen model of every seed after cycles 1, 2 and 3 (15 adapters). Nothing here chooses a model.
- MATH test, 5,000 (reported on the 4,500), usual prompt. Main reading: cycle 2 - untrained at 4,096. The 1,024 column should repeat the table above (55.2, 39.2).
- The same with the step-by-step line before the problem: does the line still add to a trained model once answers are not cut? At 1,024 it took 5.7 from cycle 2.
- GSM8K test, 1,319, its own 4 examples and "The answer is N" format, never the line. Same kind of problem, other benchmark. No GSM8K problem was trained on:
  cycle 1's dreams come from MATH-style prompts, and dreams sharing 13 words with a GSM8K test problem were dropped.
- MMLU, 1,000 questions over all subjects (`dreamlite/mmlu.py`), scored by which option letter is most likely, so no solution is written. It can show damage
  to other knowledge; it cannot show whether step-by-step writing carries over.
"Seen" as before: the 95% range of the difference excludes 0. No claim is made from cycle 3 beyond the table.
Started 19:04: gpu-test-rzsd6 (us-central1: untrained and the 6 cycle-2 models) and dream-eu-zzcc2 (europe-west4: the 6 cycle-1 and 3 cycle-3 models), 3 GPUs each,
code4.tgz (on top of 1141759), stop at 20:30. Table by `overnight/long_stats.py`, written while they ran and before any score was read.

## 2026-12-17 19:45, HumanEval as a small coding test (written before any score)
Asked for by Andwwy. Their hypothesis: we distilled chain of thought, so the gain should carry over to coding. If it does not, we say so plainly.
`dreamlite/humaneval.py` (`MODE=code`), 164 problems, one greedy completion, 1,024 tokens, pass@1. Models: untrained and the six cycle-2 models. No other model.
- Prompt: the standard one (signature and docstring), completion style, no examples.
- Two variants per model. plain: the prompt as it is. steps: the prompt and then this one line, word for word, at the indentation of the function body:
  `    # Let's think step by step in comments, then write the code.`
- The completion is kept up to the end of the function (the first line that starts at the left margin ends it), so blank lines and comments in the body stay.
- Scoring: the official unit tests, each problem in its own Python process, 10 s limit, with the official harness's safety switches (no deleting, no starting
  programs, 4 GB). The 164 reference solutions go through the same scoring first and all have to pass, or nothing is generated.
- Report: pass@1 untrained against cycle 2 (mean of 6 seeds) with the 95% range (`interval()`: 164 problems and 6 seeds), for both variants, and how many
  completions do not parse as Python. "Carries over" = the range of cycle 2 - untrained excludes 0 and is positive. With 164 problems the range is about
  +-7 points wide, so a gain of a few points cannot be seen either way. The baseline is our own untrained run; no published number is quoted.
- The scoring was tried on the Mac on hand-written right and wrong answers (`tests/test_humaneval.py`); the script as a whole cannot be tried with the model
  before the run. If the run fails it is not run again without asking.
Also decided 19:40: the Europe job is stopped once its six cycle-1 models are scored, before the three cycle-3 models. Cycle 3 is not a model we report, and
this saves about $3.50 of credit. So the long-limit table has no cycle-3 row.
- 19:48 Europe execution `dream-eu-zzcc2` cancelled by hand after all six cycle-1 models were scored. 20:05 US execution `gpu-test-rzsd6` ended on its own
  (`=== LONG OK` x3): untrained and the six cycle-2 models. 13 models scored, no cycle 3.
- 19:55 before launch, on the Mac: all 164 HumanEval reference solutions pass the scoring (also with the comment line in front), and a body of
  `return None` passes 0 of 164.
- 20:06 HumanEval launched: `gpu-test-n7j7t`, 1 task, 1 GPU, `code5.tgz` (on top of 1141759, files 0348094e3c95), MODE=code, STOP_AT 21:10 EST, no retry.
- 20:20 HumanEval ended on its own (`=== CODE OK`, 14 minutes, 1 GPU). `CANON 164/164 reference solutions pass` in the container too.

## 2026-12-17 20:30, results of the evening evaluation (plan above, 19:10 and 19:45)
Tables: `results/gcp/long/table.md`, `results/gcp/code/table.md`; written up as section E of RESULTS.md.
- MATH 4,500 at a 4,096-token limit: untrained 39.1, cycle 1 45.6, cycle 2 56.3 (+17.1 [+15.2, +19.1]). The longer limit adds +1.0 [+0.8, +1.2] after
  cycle 2 and nothing untrained. My guess before the run was "the limit holds the score down"; it does, by 1 point.
- Cycle-2 model with the step-by-step line: 49.8, -6.5 [-9.0, -4.0] against itself without. Cycle-1 model with the line: 55.4.
- GSM8K: 73.8 -> 75.1, +1.4 [-0.8, +3.5]. At 19:30 I told Andwwy "about 3 points" from seed 0 alone (76.7); seed 0 was the highest of the six.
- MMLU: 64.4 -> 63.4, -1.0 [-1.9, -0.0].
- HumanEval plain: 50.0 -> 48.9, -1.1 [-4.1, +1.9]. Andwwy's hypothesis (the gain carries over to coding) is not supported.
- HumanEval with the comment line: 15.9 -> 18.7. Both models write comment lines until the token limit; the wording was at fault.
- The same cycle-2 models scored 0.1-0.5 differently on MATH 5,000 than in the afternoon run (seed 0 identical). One most-likely answer is not
  exactly repeatable across engine settings (batch size, memory limits); the means agree (55.3 against 55.2 on the 4,500).
- Cost of the evening by task time at $3.18 per GPU-hour: long-limit run 289 task-minutes = about $15.3, HumanEval 14 minutes = about $0.75.
  With the about $75 before: about $91 of the $100 credit. The billing page lags by hours and was not read again.
- Copies on the Mac: `results/gcp/long/`, `results/gcp/code/`, and the archives `dl_long.tgz`, `dl_code.tgz` in `~/dream-lite-models`.
  Not copied: the job's own log files of these two runs under `runs/logs` in the bucket (the same lines are in Cloud Logging).
- 20:23 Bucket `dreamlite-518017-runs` deleted in the console, as Andwwy asked ("after the eval"). Google keeps it recoverable for 7 days (soft delete),
  then it is gone for good. With it go the about 140 checkpoints that were not chosen and the job log files of the evening runs. No job was running:
  `gpu-test` Succeeded, `dream-eu` Cancelled. The two Cloud Run jobs still exist; they cost nothing while idle and cannot run without the bucket.

## 2026-12-17 21:50, control: are dreams needed? Cycle 2 on real problems (written before any result)
Asked by Andwwy for the dreaming claim: so far nothing shows that dreamed problems are as good as real ones, or needed.
- What changes: only where cycle 2's problems come from. Each seed starts from its own chosen cycle-1 model (the same file the dream run continued
  from), has the same teacher (that model with the step-by-step line), the same settings and the same training seed (100 x seed + 2). The problems
  are the 6,996 MATH-train questions that are not in the quiz and not among the 4 prompt examples. Their answers are never read.
  The dream run's cycle 2 had new problems written by the cycle-1 model.
- Code: `dreamlite/cycles.py --real --first_cycle 2 --start_tag/--start_adapter --light` (tests 5 and 6 in `tests/test_cycles.py`),
  `pod/runpod_real.sh`. `--light`: MATH test is scored once, for the model the quiz chose (tag `<model>_test`), not at every checkpoint; the
  reading with the line is skipped. The quiz chooses and stops exactly as in the dream run. This halves the run time.
- Where: RunPod, 6 pods, 1 RTX PRO 6000 each (the Cloud Run GPU), same package versions. Google credit is nearly used up.
- Compared with: the dream run's cycle-2 models on MATH 4,500 at the 1,024 limit (55.2 in the afternoon run), paired by seed, `fmt(real, dream, True)`.
- Reading, fixed now: "no difference we can see" if the 95% range of real - dream includes 0; then the claim is "self-written problems do as well
  as real ones", bounded by the range. If real is higher beyond the range, dreaming costs that much. If dream is higher, say so and check why.
- Known differences that are not the problem source: real questions are longer on average and some contain [asy] drawings (dreams with [asy]
  were dropped); real MATH-train questions are closer to the test set's style than dreams are. Checkpoints are 8 steps apart in both.
- My guess before the run: real and dreamed end within 2 points of each other, because the student in both lands on the same teacher.
- 22:10 started, changes to the plan above: RunPod had only 3 RTX PRO 6000 (Workstation edition, 96 GB) at $1.69/h; the rest cost $2.69/h.
  Andwwy chose **3 seeds only** (0, 1, 2). Six pods started first at $2.69/h by my mistake were removed within a minute (about $0.10).
  Seed 1's first start died silently during setup and was started again 6 minutes later; nothing had been trained.
- Added before any MATH-test score: after each seed's control run, the same pod scores that seed's dreamed cycle-2 model again
  (tag `<model>_rp`, quiz and MATH test). Reason: the same model scored 0.1 to 0.5 points differently between two Cloud Run engine
  settings, so real and dreamed are compared on one GPU and one engine. The afternoon scores are reported beside them.
- 23:05 seed 0's training stopped at step 62: out of memory inside its 38 GB share (real questions are longer than dreams). Resumed from
  the saved step 56 with a 52 GB share (`TRAIN_FRAC=0.55`); quizzes up to step 56 were already done and are kept.
- 23:12 seed 2 finished. Its dreamed cycle-2 model scored 56.9 on tonight's pod and 55.5 in the afternoon (MATH 4,500). Added after seeing
  this: both seed-2 models are scored a second time on the same pod (tags `_rp2`, `_test2`) to measure how much one scoring run moves.
- 23:25 the repeat: one model, one pod, two greedy scoring runs give different scores. Dreamed seed 2: 56.87 then 55.84; real seed 2: 55.76
  then 55.07 (MATH 4,500). Only 27% of the 4,500 answers are the same text in both runs and about 420 change between right and wrong. So one
  scoring run moves by about 0.5 points, more than the "0.1 to 0.5" seen earlier. From here every model of this control is scored twice on
  its pod and a problem's score is the mean (`overnight/real_stats.py`). The afternoon and evening tables used one run per model: their
  6-seed means are safe (noise about 0.2), single-seed numbers are not good to better than a point.
- 23:20 seed 0: a better quiz at step 72, so by the stop rule it trains on. Restarted from the saved step 72 with a later deadline (00:21).
- 23:27 Andwwy: stop seed 0 and use what we have; then: throw seed 0 away. Seed 0's training was stopped at step 79 (best quiz so far at
  step 72), its pod stopped, and none of its test scores were read or copied. Seeds 1 and 2 ended by the stop rule.
- 23:45 result, 2 seeds (MATH 4,500, two scoring runs per model on the pod): real 55.1 and 55.4, dreamed 54.0 and 56.4; real - dreamed
  +1.1 and -0.9, mean +0.1, paired range [-9.3, +9.4] (2 seeds bound nothing). Real - cycle 1: +10.1 [+8.1, +12.0].
  Reading by the rule fixed at 21:50: "no difference we can see". My guess (within 2 points) held for both seeds. RESULTS.md section F.
- Cost: RunPod balance $26.14 before, $17.57 after: $8.57. All three pods stopped at 23:44; they still exist (storage $0.03/h) until removed.
  Chosen real-problem models: `~/dream-lite-models/adapters/real_s1_c2.step16.pt`, `real_s2_c2.step8.pt`.
- 23:55 the three pods of this run were removed on Andwwy's OK. RunPod balance $17.48, spending back to $0.004/h (as before the run).
