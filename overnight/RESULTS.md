# Dream-Lite: results so far (2026-12-17)

One page with every result that counts. How each run was set up, and the rule fixed before it ran, is in `POD_LOG.md`.

**The question.** Can Qwen3-1.7B-Base get better at math from problems it invents and checks itself, with no correct answers given in training?

**Short answer.** Yes. Two dream cycles of learning to write step by step without being told to take it from 39.2 to 55.2 (+16.0 [+14.2, +17.7], 6 runs),
11 points above what the step-by-step prompt gives the untrained model (43.8). A third cycle made it worse. Learning from voted winners and losers gives +1.6.

## How to read the numbers

- **Score** = % right on 4,500 MATH test problems (the 5,000 minus MATH-500), one most-likely answer each, 4 worked examples in the prompt.
- **Change** = points against the untrained model, with the 95% range over problems and training runs. If the range contains 0, we cannot
  tell the change from luck. It does not mean "no effect".
- **No answer** = the output has no final boxed answer. It counts as wrong.
- Trained rows are the average of 3 training runs (seeds). Correct answers are used only to score, never to train.

## Results

| # | What the model was trained on | Score | Change (95% range) | No answer |
|---|---|---|---|---|
| 0 | Nothing (untrained) | 39.3 | | 11% |
| | **A. Change the prompt, no training** | | | |
| 1 | Untrained, "write a step-by-step solution" added to the prompt | **43.9** | **+4.6 [+3.3, +5.8]** | 10% |
| | **B. Majority vote, learn from winners and losers (ScPO's method)** | | | |
| 2 | Winner/loser pairs, 10 passes over 2,771 pairs | **40.9** | **+1.6 [+0.5, +2.7]** | 6% |
| 3 | The winners alone, same length | 38.5 | -0.9 [-2.1, +0.4] | 4% |
| | **C. Copy a copy of itself that sees more in its prompt (OPSD), 325 problems** | | | |
| 5 | Copy sees the voted solution only | 39.7 | +0.4 [-0.5, +1.3] | 13% |
| 6 | Copy sees an outvoted solution only | 39.0 | -0.3 [-1.3, +0.6] | 14% |
| 7 | Copy sees voted (2/3) or outvoted (1/3) solutions | 39.6 | +0.2 [-0.8, +1.3] | |
| 8 | Copy sees a solution to a different problem | 40.4 | +1.0 [+0.1, +2.0] | 11% |
| 4 | Copy sees the step-by-step line only, no solution, no votes | **43.3** | **+3.9 [+0.7, +7.1]** | 10% |

| | **D. Dream cycles of step-by-step training, no votes, all dreams (Google Cloud, 6 runs)** | | | |
| 9 | Untrained, scored again on Google | 39.2 | | 11% |
| 10 | Untrained with the line, scored again | 43.8 | +4.6 [+3.3, +5.8] | 11% |
| 11 | After cycle 1: copy = untrained model with the line; 14,572 dreams | **45.3** | **+6.1 [+4.9, +7.2]** | 11% |
| 12 | After cycle 2: copy = cycle-1 model with the line; new dreams by the cycle-1 model | **55.2** | **+16.0 [+14.2, +17.7]** | 11% |
| 13 | After cycle 3 (5 runs; trained to a kept model in 3) | 52.5 | +13.3 [+9.5, +17.1] | 12% |

Every trained model is tested WITHOUT the step-by-step line. In D the model of each cycle is the checkpoint with the best quiz (500 held-out
MATH-train problems, 3 sampled tries); the quiz's correct answers choose the checkpoint and never train.

## What they mean

1. **The step-by-step line is the strongest thing we found** (rows 1 and 4). Ten training steps on 320 problems moved most of its effect into
   the model: row 4, not prompted, scores 0.7 below row 1, prompted ([-3.9, +2.6]). The three runs spread widely (43.3, 41.6, 44.8).
2. **It needs no votes.** The copy in row 4 never sees a solution. Copying a voted solution without the line gains nothing we can see
   (row 5), and row 4 beats row 5 by 3.5 [+0.7, +6.4] on the same problems. (The 320 problems had been picked by vote. The next run uses all 14,572.)
3. **In B the losers matter.** Pairs beat winners alone by 2.5 [+1.3, +3.7], in all three runs.
4. **B's gain is finishing, not better solving.** Pairs gain 15 points on the 658 problems the untrained model leaves without an answer,
   and nothing we can see on the 3,842 it answers (-0.8 [-2.0, +0.5]). The step-by-step prompt gains on both.
5. Row 4 against row 2 (step by step against voting): +2.3 [-0.8, +5.5], not established.

### D, the dream cycles (rows 9-13)

6. **Each cycle moves what the line gives the teacher into the model that is not told.** Cycle 1: model 45.3, its teacher (untrained with the
   line) 43.8, +1.5 [+0.5, +2.5]. Cycle 2: model 55.2, its teacher (cycle-1 model with the line) 54.5, +0.7 [-0.2, +1.6].
7. **The second cycle is where the gain is: +9.9 [+8.4, +11.4] over cycle 1, in all 6 runs** (+8.1 to +11.2). The reason is its teacher: the
   cycle-1 model told to think step by step scores 54.5, 9.2 above itself untold [+7.6, +10.8]. Training had made the line worth twice as much.
8. **More of cycle 1 would not have done it.** Cycle 1 stayed at 44-45 from 512 to 2,560 problems; cycle 2 was at 53.5 after its first 256.
   What we cannot separate is the new teacher from the new dreams.
9. **The third cycle hurts, and the same reading says why.** Told to think step by step, the cycle-2 models score 49.5, 5.7 BELOW themselves
   untold [-7.9, -3.4]. The 3 runs that trained on that teacher land on it: 50.5 against its 49.9, and 5.1 below their cycle-2 model
   [-10.2, -0.0]. Over all 5 runs that began cycle 3: -3.1 [-7.1, +0.9]. The loop ends when the line stops helping the teacher.
10. **The quiz did not catch this.** It kept cycle 3 in 3 runs on gains of 0.4-0.7 quiz points while MATH fell 2.6-7.3. The rule "keep if the
    quiz is better" has no margin, and the best of many noisy quizzes wins by luck. The model to report is the one after cycle 2.
11. **What changed in the answers.** They are longer (median 300 characters untrained, 486 after cycle 1, 1,062 after cycle 2) and read as worked
    solutions in full sentences. The share without a final answer is unchanged (11%), but 10% are now cut off by the 1,024-token limit (8% before),
    which costs 1.0 point (measured in E). Gains at every difficulty level (level 1: 75 -> 90; level 5: 15 -> 29; seed 5, all 5,000).

### E, the same models scored again: long answer limit, the line in the prompt, GSM8K, MMLU (2026-12-17 evening)

One most-likely answer per problem with a limit of 4,096 tokens, each also scored as if cut at 1,024 and 2,048. Untrained (1 run) and the
chosen model of each of the 6 runs after cycle 1 and after cycle 2. HumanEval: untrained and cycle 2 only, one most-likely completion, 1,024 tokens. Cycle 3 was not scored (stopped to save credit; it is not a model we report).
These are new runs of the same models, so the 1,024 column differs from D by 0.1-0.2.

| Test | Untrained | After cycle 1 | After cycle 2 | Cycle 2 - untrained |
|---|---|---|---|---|
| MATH 4,500, limit 1,024 | 39.1 | 45.5 | 55.3 | |
| MATH 4,500, limit 4,096 | 39.1 | 45.6 | **56.3** | **+17.1 [+15.2, +19.1]** |
| MATH 4,500 with the step-by-step line, limit 4,096 | 43.6 | 55.4 | 49.8 | +6.2 [+3.8, +8.6] |
| GSM8K test, 1,319 (never trained on) | 73.8 | 73.9 | 75.1 | +1.4 [-0.8, +3.5] |
| MMLU, 1,000 questions, option letter | 64.4 | 63.4 | 63.4 | -1.0 [-1.9, -0.0] |
| HumanEval, 164 coding problems, pass@1, plain prompt | 50.0 | | 48.9 | -1.1 [-4.1, +1.9] |

12. **The answer limit was not hiding much.** 4,096 instead of 1,024 tokens: +1.0 [+0.8, +1.2] after cycle 2, +0.1 after cycle 1, 0 untrained.
    2,048 already gives all of it. 5.7% of cycle-2 answers still run to 4,096 tokens: those repeat themselves and do not end.
13. **The trained model does not get better with the line in its prompt; it gets worse:** 49.8 against 56.3 without, -6.5 [-9.0, -4.0]
    (per run 47 to 54). After cycle 1 the line still adds +9.8 [+8.4, +11.2]; untrained +4.5 [+3.2, +5.7]. This is point 9 measured again.
14. **GSM8K: no gain we can see.** +1.4 [-0.8, +3.5]; per run 74.5 to 76.7 against 73.8. No dream sharing 13 words with a GSM8K test problem
    was trained on. Its answers are 150 tokens long and the untrained model already writes the steps there, so there was less to add.
15. **MMLU: about 1 point lower, at the edge of what we can see** (-1.0 [-1.9, -0.0], the same after cycle 1 and cycle 2). MMLU is scored
    from the option letter with no written answer, so it tests whether other knowledge was damaged, not whether step-by-step writing carries over.
16. **Coding (HumanEval): the gain does not carry over.** The hypothesis written down before the run was that distilled step-by-step
    thinking would help coding too. It does not: 48.9 after cycle 2 against 50.0 untrained, -1.1 [-4.1, +1.9]; per run 47.6 to 50.6. With 164
    problems a change under about 4 points cannot be seen, so this rules out a large gain or loss, not a small one. The trained models write
    the same kind of code as before: half of the completions are identical to the untrained model's (80-93 of 164), the body is as long (214
    against 226 characters) and has no more comments (0.3 lines against 0.2). 2-4 completions of 164 do not parse as Python, before and after.
    What was trained is how the model writes a MATH solution after our four worked examples; a bare function to complete does not call on it.
17. **Left out of the paper (Andwwy, 2026-12-17): HumanEval with our "think step by step in comments" line.** It is a failed prompt, not a
    result. For the record: the line breaks HumanEval for both models (15.9 untrained, 18.7 trained, about 30 points below the plain
    prompt). The line was `# Let's think step by step in comments, then write the code.` after the docstring. The models then write numbered
    comment lines until the 1,024 tokens run out and never reach the code (untrained: 122 of 164 hit the limit; trained: 102-117). This says
    the wording was a bad prompt for a completion model, not that reasoning hurts coding. The trained model stops a little more often, +2.8
    [-2.4, +8.1], which is not a difference we can see.

### F, are dreams needed? Cycle 2 on real problems (2026-12-17 night, 2 seeds)

The control for the dreaming claim. Cycle 2 was run again from each seed's own cycle-1 model, with the 6,996 real MATH-train questions
(answers never read) in place of the problems that model dreamed. Same teacher, settings, training seed and stop rule. Plan, written
before any score, and what changed on the way: `POD_LOG.md`, 2026-12-17 21:50. Table: `results/runpod_real/table.md`.

| seed | cycle-1 model | cycle 2 on real problems | cycle 2 on dreams, same pod | real - dreamed |
|---|---|---|---|---|
| 1 | 45.5 | 55.1 (kept at 512 problems, quiz 49.7) | 54.0 (kept at 512, quiz 48.1) | +1.1 |
| 2 | 44.8 | 55.4 (kept at 256 problems, quiz 50.2) | 56.4 (kept at 768, quiz 50.4) | -0.9 |
| mean | 45.2 | 55.3 | 55.2 | +0.1 |

MATH 4,500, 1,024-token limit, every model scored twice on the pod and averaged.

18. **Real questions do what dreams do, as far as 2 seeds can show.** Real - cycle 1 is +10.1 [+8.1, +12.0]; the dreamed cycle gave the
    same size of gain. Real - dreamed is +0.1 with one seed on each side of zero. With 2 seeds the paired range is [-9.3, +9.4], which
    bounds nothing: this is "no difference seen", not "shown equal". The quiz curves also match at equal problem counts.
19. **So the gain of cycle 2 does not come from the problems being self-written.** What cycle 2 needs is problems of the right kind and the
    new teacher. Dreaming's value is that it supplies such problems without a dataset; it is not better than real questions.
    Not tested: cycle 1 on real questions (cycle 1 used dreams in both arms).
20. **One scoring run is not repeatable.** The same model on the same pod scored 56.87 then 55.84, another 55.76 then 55.07. Between two
    greedy runs only 27% of the 4,500 answer texts are identical and about 420 answers change between right and wrong. One run moves by
    about 0.5 points. The 6-seed means in D and E are safe (about 0.2); single-seed numbers there are good to about a point only.
21. **Seed 0 is left out.** Its control run kept finding slightly better quizzes (47.1, 47.7, 48.5), ran out of memory once (real
    questions are longer; resumed, nothing lost) and was stopped by Andwwy at step 79 before the stop rule ended it. It was dropped before
    any of its test scores were read. Seeds 3 to 5 were not run (no pods at the agreed price).

## What not to claim

- "Better than prompting" holds only for D after cycle 2 (+11.4 [+9.7, +13.1] over the line in the prompt). For A-C it does not: the line in the
  prompt does as well as that training, and the untrained model scores 41.5 with the standard Minerva examples instead of ours
  (an earlier session, where our own examples gave 38.9), above row 2.
- Not "no labels anywhere" for D: 500 labelled problems choose the checkpoint and stop each cycle. Not "3 cycles help": the third hurt.
- How E is used in the paper (Andwwy, 2026-12-17): GSM8K and plain HumanEval are the transfer tests (no change we can see); MMLU is the
  damage test (no written answer, so it cannot show transfer): about 1 point lower at most. Published work agrees for code: plain chain of
  thought adds 0.82 points on HumanEval for ChatGPT (Li et al., Structured Chain-of-Thought Prompting for Code Generation, Table 2).
- Not "the gain carries over to other tasks": GSM8K +1.4 [-0.8, +3.5], HumanEval -1.1 [-4.1, +1.9], MMLU -1.0 [-1.9, -0.0] (E). The gain is on MATH.
- Not "the trained model does even better with the step-by-step prompt": it does 6.5 points worse (E, point 13).
- Not "the model reasons better" as a proven mechanism: we see longer worked solutions and more right answers; one prompt format, one model, one benchmark.
- Not "majority vote makes C work". The vote chose the 325 problems, but its answer made no difference we can see.
- Not "longer training fixed the pairs". Learning rate, votes and passes changed together since the 1-pass run (38.8, no gain).
- Not "distilling a prompt is new". It is known work and has to be cited.
- The quiz (500 problems) agrees only in part: with 3 sampled tries rows 2 and 4 gain 10 and 4 points; with one most-likely answer row 2 gains nothing.

## Earlier method (winners only, 100k tokens, 8 runs)

+1.8 [+0.6, +3.0] on the same 4,500 problems (40.6 against 38.9), about as much as the pairs in row 2. A control that ignored the votes gained
+1.0 [+0.1, +1.9], and the gap between them is not established (+0.8 [-0.2, +1.7]). Tested the old way (adapter merged into the weights, before
the audit), so it does not belong in the table above. See "audit of the whole setup" in `POD_LOG.md`.

## Is the training long enough?

| | Ours | Paper |
|---|---|---|
| Pairs (B) | 2,771 pairs, 10 passes, 1,730 steps of 16 | ScPO on MATH, round 1: 1,800 pairs, 10 passes, about 1,100 steps of 16 |
| OPSD (C) | 325 problems, 10 steps of 32 | up to 30,000 problems, 50-100 steps of 32, at a 4 times smaller learning rate |
| Rounds of dreaming | 1 | ScPO 2, IRPO 4 |

- B is at the paper's scale for one round.
- C is much shorter. Row 4's loss is still falling at step 10 (0.015 to 0.006) and its runs differ by up to 3 points, so it may not have finished learning.
  The next run trains it on up to 6,400 problems.
- What we have not done is a second round: dream again with the trained model, vote, train. ScPO went from 17.4 to 19.7 on MATH that way.

## Where things are

| Rows | Job script (`pod/queue/`) | Scores (`results/overnight_pod/results/`) |
|---|---|---|
| 0 | `done/140_opsd2.sh` | `c2_base*.json` |
| 1 | `done/165_prompt_only.sh` | `prompt_next.json` (`prompt_same.json`: the line as the copy read it, 43.4) |
| 2, 3 | `done/170_pairs_10pass.sh` | `p10_pair_s*_b.json`, `p10_win_s*_b.json` |
| 4 | `180_opsd2_lineonly.sh` | `opsd2_lineonly_s*.json` |
| 5, 6, 8 | `done/140_opsd2.sh` | `opsd2_voted_s*.json`, `opsd2_outvoted_s*.json`, `opsd2_other_s*.json` |
| 7 | `done/160_opsd2_mix.sh` | `opsd2_mix_s*.json` |
| 9-13 | `pod/gcp_job.sh` runs `dreamlite/cycles.py` | `results/gcp/results/cot_s*.cycles.json`; table by `overnight/cycles_stats.py --dir results/gcp` |

| E | `pod/gcp_job.sh` MODE=long runs `dreamlite/longeval.py`, `dreamlite/mmlu.py` | `results/gcp/long/results/long_*.json`; table by `overnight/long_stats.py --dir results/gcp/long`, saved as `results/gcp/long/table.md` |
| E, HumanEval | `pod/gcp_job.sh` MODE=code runs `dreamlite/humaneval.py` (scoring checked by `tests/test_humaneval.py`) | `results/gcp/code/` (every completion with pass or fail); table by `overnight/code_stats.py --dir results/gcp/code`, saved as `results/gcp/code/table.md` |

The table script also needs `results/gcp/outputs/` (every answer of the chosen models, 238 MB), and E needs `results/gcp/long/outputs/` (246 MB). Those folders are not in git; they are on Andwwy's Mac.

Ranges: `overnight/consolidate_stats.py`. Training data: `results/overnight_pod/nights/` (`pairs2.*`, `teach6.*`).
The JSON files score all 5,000 problems, so they differ from the table by a few tenths.
