# Does OPSD need a correct reference? What others found (searched 2026-12-16)

Our result (job 130, Qwen3-1.7B-Base, self-written problems, 3 seeds, MATH test 4,500): untrained 38.6, voted reference 42.9,
outvoted reference 42.0. These numbers and the papers marked [read] were checked in the text; the others come from search agents.

## Closest
- [read] **On-Policy Self-Distillation Does Not Require Verified Privileged Information**, Radevski et al., arXiv 2611.35936 (Nov 2026).
  Correct and incorrect references give the same gain (+1.95 both, text math); SFT on incorrect ones is weaker. Right and wrong
  references push nearly the same word choices and differ mainly at the final answer. References come from a larger model; real problems.
- [read] **On-Policy Self-Training: Data-Free Self-Improvement in LLMs (OPST)**, Sick et al., arXiv 2610.32770 (Oct 2026).
  The model writes problems and references, filters by consensus, trains with OPSD. Closest to dreaming + OPSD. Works on Qwen3-4B-Base
  (GSM8K +13.3). With 75% wrong answers (filters off) it loses 1.9 points and SFT loses 5.7. AGAINST "anything works": on Gemma 4 E2B / MMLU
  the gain is 10.2 with the full reference, 3.1 without one, 2.7 with another problem's.
- [read] **What Does Privileged Information Add to OPSD?**, arXiv 2609.20612 (Sep 2026). Qwen3-1.7B: no reference already gains +1.80;
  correct references add a small amount that does not survive correction for multiple tests. Teacher uses thinking mode.
- [read] **Does self-distillation improve reasoning?**, Adhinarta et al., arXiv 2610.18613 (Oct 2026). Correct, missing and shuffled references
  score about the same; the correct one is best in 3 of 18 settings. Gain credited to the teacher's thinking mode.
- [read] **Privileged Solutions or Context-Induced Teacher Behavior?**, Ichihara et al., arXiv 2608.09228 (Aug 2026). Another problem's solution, or
  one with a planted error, works as well; a trivial "1+1" example does badly.
- **Rethinking Privileged Information in OPSD**, arXiv 2608.18271; **Shuffled OPSD**, arXiv 2611.04958: same direction.

## Label-free, majority vote as the reference
- [method read] **OPSD without Any Supervision (u-OPSD)**, Li et al., arXiv 2608.06296: voted solution as reference, vote share >= 1/2, trains on the disagreeing
  attempts. Real problems.
- **CANON**, arXiv 2607.13643: own consensus solution close to the gold one; confidently wrong votes hurt (agent report).

## What we did not find
- An untrained model given the teacher's instruction in its own prompt, as a baseline (none in the papers opened).
- The same test as ours: own minority-vote solutions against majority-vote ones, on self-written problems.

## Added from the last search agent
- **CoDA**, arXiv 2608.08764 (Aug 2026): consensus against minority solutions in self-distillation. Dropping problems whose vote is wrong
  adds about 0 (agent report; see the paper before citing).
- **GATES**, arXiv 2602.20574 (Feb 2026), Qwen3-4B-Base: AGAINST us, removing the agreement filter costs about 28% of the benchmark gain
  (agent report).
