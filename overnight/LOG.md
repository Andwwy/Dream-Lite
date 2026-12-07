# Overnight log (times UTC)

## 03:05 start
- Browser read works; 001_b0_t4 started 03:04.
- Added `rehearse.py --save_samples` (every sample + extracted answer), `dreamlite/refilter.py` (filter
  variants from saved samples, no generation), `imagine.py --save_raw` (every completion and its fate).
- `overnight/data/n1_agree3plus.jsonl`: the 1,671 night-1 dreamed problems with >= 3/8 agreement
  (no gold involved; dreamed problems have none). Re-rehearsing only these is ~40% of a full rehearse,
  and covers every filter variant with agreement >= 4.
- Queued 003/004 (n1 one pass, seeds 1, 2: noise floor), 005 (half a pass), 006 (re-rehearse with
  saved samples, seed 1, then default 5-7/p2 filter on the fresh samples), 007 (imagine cut-off diagnosis).

## 03:15 analyst finished (overnight/analysis.md committed)
- Headline taken on board: most 1-pass gain sits on problems b0 never answered (format), not reasoning.
- `result()` in lib.sh now adds `<set>_split` (correct on b0_t4-answered vs b0_t4-unanswered problems)
  whenever b0_t4 outputs exist. A recipe counts only if it gains on the answered subset or beats the
  format-only control.
- `imagine.py`: dreamed problems are now deduplicated against dev too (exact key + 13-gram); new `--levels`.
- `refilter.py --any_sample`: format-only control (random answered samples, votes ignored).
- Queued 008 (n1, curate --first_match, 1 pass), 009 (format-only control from rr1 samples),
  010 (rr1 5-7 vote filter, curated: the matched counterpart of 009).

## 03:20 b0_t4 done; all training jobs OOM on the T4
- b0_t4: dev 45.8, gsmdev 83.4 (686 s for model download + both sets; 4090 bf16 dev was 45.2).
- 002-005 died in 15-25 s: CUDA OOM in the training forward (peak was 15-16 GB on the 4090; T4 has 15 GB).
  Fix: gradient checkpointing (non-reentrant) when DREAMLITE_GRAD_CKPT=1, set in lib.sh. Same batches,
  same updates, only slower. Re-queued as 006a-d so they run right after 006. 006's own training step
  (rr1_57_p2) will also OOM, but its saved samples survive for 009/010.

## 03:27 division of labour
- A pod runner (branch overnight-pod) owns large generation (16k dreams, level 4-5 seeds, night 2, bf16
  test sets). The T4 stays on training-recipe questions over night-1 data and the rr1 re-rehearsed samples,
  the format-only control, and the imagine cut-off diagnosis (007; findings will be written here).

## 03:35 queued 011-017 (recipe sweep on cleaned targets, filter variants on rr1 samples)
- 011 two passes; 012 lr 5e-5; 013 lr 2e-4; 014 one solution/problem x 2 passes; 015 band 4-7;
  016 band 5-8; 017 up to 4 distinct majority solutions/problem. All seed 0, one change each from
  "cleaned night-1, 1 pass, lr 1e-4, r16". Will be re-based on whichever of 006a/008 wins.

## 03:40 read POD_LOG
- Pod: the November n1 1-pass adapter scores dev 45.8 = b0_pod on the new stack (Nov +2.0 was checkpoint
  pick + numerics). Greedy decoding flips ~6% of dev problems across stacks. Pod runs n1 raw seeds 1-2 and
  curated seeds 0-2, pass sweeps, hard and big nights.
- So I dropped 006b/006c (raw n1 seeds on the T4: the pod measures that seed spread 7x faster). The T4 keeps
  one anchor per data variant and covers what the pod does not: learning rate, rank, fraction of a pass,
  one vs many solutions, filter bands and the format-only control from the rr1 samples.
- Imagine cut-off cause (pod, from hard.raw): complete problem, blank line, then a solution with no
  "Solution" marker, so no stop string fires. 007 will measure it on default seeds.

## 04:20 pod results read (night-1 seed floor)
- Pod b0 dev 45.8; n1 1 pass raw seeds: 45.8/44.8/45.8; curated: 47.0/46.4/45.2. Every run loses 2-9
  b0-answered problems and gains 4-8 of the 43 unanswered. Hard seeds: no help; passes 2-3 hurt.
- Training-seed spread at 1 pass is about +-1 dev point. So on the T4 one seed per variant can only detect
  effects >= ~2.5 points; I will seed-replicate whatever looks best.
- 006 (rr1 rehearse, 13,368 samples) is still running at 61 min: T4 generation is far slower than hoped.

## 04:43 006 rr1 rehearse finished (80 min)
- T4 vLLM fp16 throughput: 452 output tok/s at k=8 (4090 bf16: 8,298) -> ~18x slower. Generation is
  the expensive thing on the T4; a dev+gsmdev eval is ~5-6 min of generation.
- rr1 (seed 1, 1,671 night-1 problems with >=3/8 seed-0 agreement): 574 kept at 5-7 (236/188/150 at
  5/6/7), 118 unanimous, 979 no majority. Night 1 kept 594 from all 4,000, so almost every keepable
  problem is in the >=3 subset, and fresh votes keep about as many. Its training step OOMed (old commit);
  010 trains the curated version of the same filter.

## 04:58 006a n1 raw, 1 pass, s0 on the T4: dev 45.6, gsmdev 83.6 (b0_t4 45.8 / 83.4)
- b0_t4 answers 460 of 500 dev problems (229 right). n1: 226/460 answered (-3), 2/40 unanswered (+2).
  Same picture as the pod: one pass of night-1 dreaming does nothing on dev.
- T4 timings: train 1 pass (72 steps, 200k tokens) 158 s with grad checkpointing; whole job 805 s.

## 05:07 006d half a pass: dev 45.4, gsmdev 83.6 (answered 224/460, unanswered 3/40). Also null.

## 05:12 007 imagine cut-off diagnosis (540 prompts, seed 7, default seeds; 191 s on the T4)
- 48% hit the 300-token cap (night 1: 39%). Of 261 cut completions, 259 contain a blank line, 238 contain
  "problem" (mostly "### Problem 2:" headers), 82 numbered lists, 53 "solution", 14 a box.
- Read 12: each is a complete problem, then a blank line, then an unmarked worked solution (or Python code
  with ```output), then "### Problem 2: ..." in markdown. None of the stop strings ("\nProblem:",
  "\nSolution") match "### Problem 2:" or an unmarked solution.
- Cause: the stop strings assume the few-shot format continues; the model switches to markdown/chat format.
  Fix the cause: stop at the first blank line (the pod's `--stop_par`), or keep the text before the first
  blank line of a cut completion. Raising the cap would only keep more junk. Confirms the pod's reading.

## 05:30 008 n1 curated (first_match) 1 pass s0: dev 45.2, gsmdev 83.2 (answered 221/460 = -8, unanswered 5/40)
- Pod (04:37) finds the answered-subset net ranges -10..+6 across training seeds of one recipe: single-seed
  knob tests detect only large effects. So I cut the single-seed sweep to the knobs with a real prior and
  spend the time on seeds of the key comparison instead:
  removed 014 (1 sol x 2 passes), 015 (band 4-7: analysis predicts worse), 018/019 (rank), 020 (quarter pass:
  half was already null). Added 010a/010b = training seed 1 of the format-only control (009) and of the
  matched vote filter (010). Remaining after that: 011 (2 passes), 012 (lr 5e-5), 013 (lr 2e-4),
  016 (band 5-8), 017 (4 solutions/problem).

## 05:38 009 format-only control (votes ignored), 1 pass s0: dev 45.2, gsmdev 83.8 (answered 220, unanswered 6/40)
- Indistinguishable from every vote-filtered run so far (45.2-45.6). Note: the glob runs 010a/010b before 010
  (locale collation ignores "_"); harmless.

## 05:53 010a format-only control seed 1: dev 43.8, gsmdev 84.6 (answered 217, unanswered 2/40). Format control 2 seeds: dev 44.5, gsmdev 84.2.

## 06:08 010b rr1 vote filter 5-7 curated, seed 1: dev 47.2 (+1.4), gsmdev 83.2 (answered 232 = +3, unanswered 4/40). One seed; s0 (010) is running.

## 06:12 pod: damage tracks tokens trained; vote-filtered targets are short and shorten outputs
- Pod big night: big57 dev 46.0 / 42.8 / 40.8 at passes 1/2/3; format control 44.4 at budget. Outputs ~11% shorter.
- New T4 test (cheap, one knob): `refilter --pick longest` keeps the 2 longest majority solutions instead of
  the first 2. Queued 011 (s0) and 014 (s1). Removed the 2-pass job (pod's dose curves cover amount).
- RESULT lines now carry `dev_len` (mean output tokens). b0_t4's length was not printed; the 4090 b0 dev
  mean was 215.5 tokens, fine-tuned T4 runs so far 186-199.

## 06:22 010 rr1 vote filter 5-7 curated, seed 0: dev 48.0 (+2.2), gsmdev 82.8 (answered 236 = +7, unanswered 4)
- rr1_57fm, 2 seeds: dev 47.6 (+1.8), answered +7/+3, gsmdev 83.0 (-0.4).
- Format-only control on the same samples, 2 seeds: dev 44.5 (-1.3), answered -9/-12, gsmdev 84.2 (+0.8).
  Vote filter minus format control: +3.1 dev, +16 answered problems on average. First sign that the votes,
  not only the format, carry signal. But night-1 votes (n1fm, same filter, T4 s0) gave 45.2, and the pod's
  n1fm seeds gave 47.0/46.4/45.2: rr1's edge over n1 may be luck of the sampled targets.
- Re-based the lr jobs on rr1_57fm (012 lr 5e-5, 013 lr 2e-4), added 011b = seed 2 of rr1_57fm, and
  015 = rr1 5-7 AND night-1 >= 5 with the same majority (two independent votes; `refilter --agree_with`).

## 06:36 011 longest 2 majority solutions (rr1 5-7, curated) s0: dev 45.4 (answered 223 = -6), gsmdev 85.0 (+1.6), dev_len 207 (first-2: 192)
- Longer targets do make outputs longer, and gsmdev rises, but dev falls 2.6 vs the first-2 pick at the same
  seed. Not supportive of 'short targets cause the damage' on MATH; seed 1 (014) still queued.

## 06:50 011b rr1_57fm seed 2: dev 45.2 (answered 223 = -6), gsmdev 84.4
- rr1_57fm over 3 training seeds: dev 48.0/47.2/45.2 = 46.8 +- 1.4 (+1.0 vs b0_t4), answered +7/+3/-6,
  gsmdev 82.8/83.2/84.4 = 83.5 (+0.1). The seed-0 peak was mostly seed luck, as the pod warned.
  Vote filter minus format control (2 seeds, 44.5): +2.3 dev; suggestive, not established.

## 06:55 pod 3-seed table read: nothing at <= 1 pass differs from B0 on dev; damage grows with tokens; night 2 adds nothing.
- Queued 018 = format-only control seed 2, so the T4 has a matched 3 x 3 seed comparison (vote filter vs format).

## 07:02 012 lr 5e-5 (rr1_57fm, s0): dev 46.2 (answered 228 = -1), gsmdev 83.2. Between b0 and lr 1e-4 s0 (48.0); within seed noise.

## 07:40 Colab runtime disconnected during 013 (lr 2e-4); restarted the cell (no CAPTCHA). 013's result is lost.
- 07:20-07:26 a tool outage stopped me; I handed back an interim report and then resumed.
- Pod 07:05: monotone dose-response on big-night pairs, best at 100k tokens (dev 47.3 +- 0.6, 3 seeds), and at
  200k the vote filter (46.7) is no better than the matched control (45.6) within noise. My rr1 vote-vs-control
  gap (+2.3 dev, 3 vs 2 seeds) is the one disagreeing result, so the rest of the night settles it.
- Removed 013-018. New queue: 030 b0_t4 test; 041 rebuild rr1 samples if the VM was recycled (80 min);
  then interleaved arms: 042 vote s0, 043 format s0, 044 vote s1, 045 format s1, 046/047 vote/format at
  100k tokens (dev only), 048 vote s2, 049 format s2. Fresh tags (v57_*, fmt_*), so new seeds/new draws are
  not mixed up with the earlier rr1_57fm/rr1_fmt runs.

### Final-check choice (written before any test-set number exists for any fine-tune)
Chosen by dev only: (1) rr1_57fm = rr1 votes, agreement 5-7 of 8, first 2 majority solutions, curate
--first_match, 1 pass, lr 1e-4, r16 (best multi-seed dev: 46.8 over 3 seeds); (2) its matched format-only
control (same samples, votes ignored), which is needed to interpret (1); (3) b0_t4. Test sets: math500 and
gsm8k, evaluated in the same job as dev for each fresh training seed (042-049), paired against b0_t4.
Not chosen: longest targets, lr 5e-5, half pass, night-1 variants (all <= 46.2 on dev, single seeds).

## 07:45 Colab refuses a GPU: "Cannot connect to GPU backend ... due to usage limits". Night over on the T4.
- Closed the dialog (did not connect without a GPU, did not buy anything). Pushed colab/STOP. The queued
  jobs 030 and 041-049 never ran; they stay in colab/queue/ as a ready-made plan for the vote-vs-format
  question with test sets. No test-set number exists for any T4 fine-tune; the pre-registered final check
  above was not executed.
