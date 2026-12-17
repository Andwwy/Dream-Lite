# Can a model learn to do alone what voting or a prompt makes it do?

Collected 2026-12-17 by an Opus agent that opened each paper. Numbers are the papers' own, scored with one answer and no vote after training.
Check a number in the paper before putting it in the report.

## How this fits the SLEEP paper (2606.03979 v2, §3.4)
- Dreams are synthetic data the model makes itself (§1, §3.4).
- "any synthetic data generation process for self-improvement ... can be incorporated in this stage" (§3.4). Our way of training on dreams fits there.
- Its signal: a dream is rewarded if the model fine-tuned on it scores better on the downstream task (Eq. 5). The paper does not say who picks the
  task or the measure, or whether the measure uses correct answers.
- Ours: the signal is the model's own behaviour with a step-by-step instruction. We chose the instruction; the model did not find it.

## Voting
| Paper | Where | Model, data | Base -> voted -> after training | Labels | Against our result |
|---|---|---|---|---|---|
| LMSI (2210.11610) | Table 3, 8 | PaLM-540B, GSM8K | 56.5 -> 74.4 -> 73.5 | no | disagrees: keeps 95% |
| LMSI | Table 8 | UL2-20B, GSM8K | 5.4 -> 6.4 -> 6.1 | no | small gain either way |
| LMSI | Table 8 | UL2-20B, ARC-c | 49.9 -> 54.9 -> 50.9 | no | agrees: keeps 20% |
| ScPO (2411.04109) | Table 2 | Llama-3-8B, MATH | 14.46 -> 18.20 -> winners only 16.78 / 16.96, pairs 17.36 / 19.72 (rounds 1 / 2) | checkpoints picked on a labelled dev set | partly: pairs pass the vote after 2 rounds |
| ours | RESULTS.md | 1.7B, MATH | +8.0 with 8 votes (MATH-500); trained: pairs +1.6, winners only -0.9 (MATH 4,500) | quiz only | |

## A prompt, or reasoning steps
| Paper | Where | Model, data | Base -> prompted -> after training | Against our result |
|---|---|---|---|---|
| On-Policy Context Distillation (2602.12275) | Tables 1-4 | Qwen3-8B, DAPO-Math | 75.0 -> 77.6 -> 79.7 | agrees; the context is experience text the model wrote |
| Learning by Distilling Context (2209.15189) | Table 3 | T5-small, 8-digit addition | 0 -> 93 -> 95 | agrees, toy task; teacher was fine-tuned with labels |
| Distilling System 2 into System 1 (2407.06023) | §4.5, Table 4 | Llama-2-70B, GSM8K | 7.58 -> 52.77 -> 7.13 | not the same test: the targets were final answers only, with the steps removed |
| OPSD (2601.18734) | Table 2 | Qwen3-1.7B, AIME/HMMT | 28.8 -> 30.0 | same method, but its teacher reads the correct solution |
| ours | RESULTS.md row 4 | 1.7B, MATH 4,500 | 39.3 -> 43.9 -> 43.3 | |

## What we can say
- Voting can be distilled without labels: large models and repeated rounds keep most of it (LMSI 540B, ScPO 8B). In smaller or harder settings less
  carries over (LMSI 20B, winners-only on MATH in ScPO), as with us.
- Same method, same 320 problems: a teacher that reads the step-by-step line beats a teacher that reads a voted solution by 3.5 [+0.7, +6.4].
- No paper was found that compares distilling a vote with distilling a prompt in one setup, or that measures at this size how much of a vote is kept.
- Possible reason, ours and not established: the prompt changes each single answer, which training can copy; a vote is a property of 8 answers together.
- Do not say step by step has the higher ceiling. Voting gains more when used directly; step by step is the one that carried over.
- Not comparable: TTRL (2504.16084, trains on the test questions) and SRT (2505.21444, RL with the vote as reward, reports collapse).
