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
