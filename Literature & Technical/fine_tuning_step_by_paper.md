# What each paper does at the fine-tuning step

Scope: only the training decision, i.e. how the model is updated once it has its own generated
data. Section and table numbers are from the arXiv HTML versions, read 2026-12-16.

| Paper | Update rule | What decides which data is good | Gold answers used in training? | Where |
|---|---|---|---|---|
| SLEEP (2606.03979) | Plain fine-tuning (SFT, LoRA) on each dream, then ReST-EM to train the dream generator | A dream is rewarded if the model fine-tuned on it does better on the task | Yes, to score the dreams | §3.4 |
| SEAL (2506.10943) | Same: SFT inside, ReST-EM outside. Tried GRPO and PPO, found them unstable | Same: score after fine-tuning | Yes, to score | §3.1 |
| ReST-EM (2312.06585) | SFT on the samples that pass; restarts from the base model each round | Answer is correct | Yes | §3 |
| LMSI, Huang et al. (2210.11610), **our current method** | SFT on all majority-answer solutions | Majority vote | No | §3.1-3.2 |
| **ScPO (2411.04109), proposed** | DPO on (majority, minority) solution pairs + SFT term on the majority one, both weighted by vote gap | Majority vote | No | §2 |
| IRPO (2404.19733), ScPO's parent | DPO on (correct, incorrect) pairs + SFT term on the correct one | Answer is correct | Yes | §2 |
| R-Zero (2508.05004) | RL (GRPO) for both the question writer and the solver | Majority vote; keeps questions with 3-7 of 10 votes | No | §2.2-2.4, §3.1 |
| TTRL (2504.16084) | RL (GRPO), on the unlabeled test questions | Majority vote (64 samples) | No | §2.2, §3.1 |
| OPSD (2601.18734), Chengming's branch | Per-token forward KL to the same model shown the reference solution | The reference solution | Yes | §3.2, §4.3.1 |

## Our decision (2026-12-16): train on winner/loser pairs, not on winners alone

**What we do.** The model solves each dreamed problem 8 times. Solutions are grouped by final answer,
and the size of a group is its vote count; nothing else judges them. The winner is a random solution
from the largest group and the loser a random finished one from the smallest. We train with ScPO's
loss. A problem is skipped if its largest group has fewer than 4 of 8 solutions, or if it has no
finished loser (for example, all 8 agree).

**Why.**
- Our earlier runs trained on winners only (LMSI). IRPO reports that the losers then gain probability
  too: "otherwise their probability increases along with the chosen samples" (§3.1, also Figure 2a).
  Winner and loser share most of their steps, so raising one raises the other.
- The pair trains on the difference between the two, which is the part we want the model to learn.
- IRPO picks pairs with gold answers. We take its loss, and ScPO's vote in place of gold answers, so
  our training stays label-free.
- We keep the SFT term, because pairs alone did worse in IRPO (61.8 vs 73.1, Table 1).

**How to word it.** IRPO observed the rise in loser probability, but offers it only as a hypothesis for
why pairs score better. It was measured on Llama-2-70B-chat. We have since
measured the rise on our own model (next paragraph), so we can say "reported by IRPO, and seen in our runs".

**Our difference from ScPO.** The loser must be a finished solution. Otherwise the model could improve
just by learning to finish, which is where most of our earlier gain came from.

**Our data.** Of 15,035 saved dreamed problems, 4,121 have at least 4 of 8 votes and 10,914 are skipped.
Of the 4,121, 463 are unanimous and 298 have only unfinished losers, leaving 3,360. Removing ties, broken answers and
losers that only restate the winner left 3,298 pairs (2,998 train, 300 held out).

**Check done (2026-12-16, 300 held-out pairs, 3 seeds, full pass).** Average change in log-probability:
winners only raised winners by 14.1 and losers by 13.7 (the winner gained more in 52% of pairs). Winner/loser
pairs raised winners by 7.6 and losers by 0.9 (78%). With roles assigned at random: 4.9 and 4.4 (53%).
The quiz did not improve over winners only, and one pair seed broke: see `overnight/POD_LOG.md` on
`main`.

**Steadier rerun (2026-12-16, 16 pairs per step, decaying learning rate).** Less spread between seeds, but still
level with winners only: quiz 37.5 vs 39.4, greedy 44.2 vs 45.0 (base 33.2 and 46.0). Pairs end without a boxed answer
about as often as the base model (11.1% vs 9.7%), while winners only drops to 1.7%. Counting answers stated without a box, the
two are equal (39.3 vs 39.4). A likely cause is our own rule that the loser must be finished.

## How many cycles

- ScPO: 2 cycles, with new problems added each time; a third gained under 1 point (Appendix B). On MATH its lead over
  winners only (LMSI) is 0.6 points after one cycle and 2.8 after two (Table 2).
- IRPO: 4 cycles on the same GSM8K problems: 73.1, 78.0, 81.1, 81.6 (base 55.6). It links the shrinking gain to the fixed
  prompts. Doubling the pairs in one cycle gave 74.8, less than a second cycle.
- ScPO's extra problems were written by Llama-3 Instruct 8B, not by the model being trained.

## How much data each paper trains on (read 2026-12-17)

| Paper | Training data | Training length | Where |
|---|---|---|---|
| ScPO, MATH | round 1: 1.8k pairs (0.6k seed + 1.2k generated problems); round 2: 3.7k | 10 epochs, batch 16, lr 5e-6 (about 1,100 steps in round 1, computed) | Table 2, §3 |
| ScPO, GSM8K | 5.3k pairs, then 6.5k | same | Table 1 |
| IRPO, GSM8K | 55-60k pairs a round, from 7.5k problems | up to 5,000 steps, batch 16, lr 7e-7, 4 rounds | §3.1 |
| LMSI | 32 solutions per question (540B model) | 10k steps, batch 32 | App. on hyperparameters |
| OPSD | up to 30k problems with solutions | 100 steps; results at step 50-100 | §4.1, Table 2 |
| R-Zero | 8,000 generated questions a round, then filtered | 15 solver steps a round, batch 128 | §3.1, App. B.1 |
| SLEEP | size not given for math | 100 steps, batch 32 | Table 5 |
| **Ours, winners only** | 2,256 problems, 4,512 solutions | up to 3 passes; quiz greedy fell as training grew (45.8 -> 43.0) | POD_LOG |
| **Ours, pairs** | 2,980 pairs | 1 pass, 187 steps of 16, lr 1e-4 | POD_LOG |
| **Ours, pairs (job 170)** | 2,771 pairs | 10 passes, 1,730 steps of 16, lr 2e-5 | POD_LOG |
| **Ours, OPSD** | 325 problems | 1 pass, 10 steps of 32 | POD_LOG |

- Size has a floor: ScPO on MATH with 0.7k pairs scored 14.76 (untrained 14.46), with 1.8k 17.36. But 6.7k less-filtered pairs
  scored 15.44, so better-voted pairs beat more pairs (Table 5; the threshold and the size change together).
- Our pair set is already larger than ScPO's round 1 on MATH. The first run made 1 pass against ScPO's 10; job 170 made 10.
- "Learning from both" in ScPO and IRPO means raising the winner and LOWERING the loser. Showing an OPSD teacher a mix of voted and
  outvoted solutions raises both, so it is not a test of that idea.

## Points to cite

1. **Plain SFT on dreams is what SLEEP and SEAL do** (SLEEP §3.4, SEAL §3.1). SLEEP also says any
   synthetic-data self-improvement process can be used in the dreaming stage (§3.4), so replacing the
   update rule stays within its framework.
2. **SFT on winners alone also raises the losers.** IRPO Figure 2a: training only on correct solutions
   raised the probability of the incorrect ones too. GSM8K, Llama-2-70B-chat, one round: base 55.6,
   SFT on winners (STaR) 65.2, pairs + SFT term 73.1 (Table 1).
3. **The SFT term is needed.** IRPO Table 1: pairs without it score 61.8, with it 73.1.
4. **ScPO beats our current method in the same label-free setting** (Llama-3 8B Base, greedy; Tables 1-2):

   | | GSM8K round 1 | GSM8K round 2 | MATH round 1 | MATH round 2 |
   |---|---|---|---|---|
   | Base | 41.17 | | 14.46 | |
   | LMSI (our current method) | 53.53 | 56.71 | 16.78 | 16.96 |
   | ScPO, no labels | 61.03 | 63.91 | 17.36 | 19.72 |
   | IRPO, gold answers | 61.41 | 64.29 | 18.64 | 20.32 |

5. **Weighting by votes helps** (ScPO Table 4, round 1): GSM8K 58.53 to 61.03, MATH 15.92 to 17.36.
6. **Vote threshold of half is best on MATH** (ScPO Table 5): 0.1k 15.44, 0.3k 16.34, 0.5k 17.36,
   0.7k 14.76. At 0.5k the chosen solution is right 57 points more often than the rejected one.

## ScPO's recipe

- 8 solutions per problem, T=0.7, top-p 0.9. Keep the problem if the top answer has at least half the votes.
- Winner: a random solution with the most common answer. Loser: a random one with the least common answer.
- Weight `w = (winner votes - loser votes) / 8`.
- Loss `= w * DPO(winner, loser; beta 0.5) + w * SFT(winner), averaged over its tokens`.
- lr 5e-6, batch 16, up to 10 epochs, epoch chosen on a labeled dev set; two rounds.
- Round 2 raises the threshold and adds 8 samples at T=1.2, because losers become rare.

## Limits when citing this for us

- ScPO is Llama-3 8B with zero-shot prompts and a much lower starting score; ours is Qwen3-1.7B.
- Its round 1 GSM8K result uses real training questions without answers, not generated ones. Generated
  questions enter in round 2 on GSM8K, and in both rounds on MATH.
- Not read yet, cited by SLEEP §3.4: Huang et al. 2025, "Self-improvement in language models: the
  sharpening mechanism". By its title it concerns the "only amplifies" question.
