# Dream-Lite: results so far (2026-12-17)

One page with every result that counts. How each run was set up, and the rule fixed before it ran, is in `POD_LOG.md`.

**The question.** Can Qwen3-1.7B-Base get better at math from problems it invents and checks itself, with no correct answers given in training?

**Short answer.** Yes, by 1.6 to 4.4 points. But none of it is above what a better prompt gives the untrained model for free.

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
| 4 | Copy sees the voted solution and the step-by-step line | **43.7** | **+4.4 [+1.9, +6.9]** | 23% |
| 5 | Copy sees the voted solution only | 39.7 | +0.4 [-0.5, +1.3] | 13% |
| 6 | Copy sees an outvoted solution only | 39.0 | -0.3 [-1.3, +0.6] | 14% |
| 7 | Copy sees voted (2/3) or outvoted (1/3) solutions | 39.6 | +0.2 [-0.8, +1.3] | |
| 8 | Copy sees a solution to a different problem | 40.4 | +1.0 [+0.1, +2.0] | 11% |
| 9 | Copy sees the step-by-step line only, no solution | not run yet | | |

Every trained model is tested WITHOUT the step-by-step line.

## What they mean

1. **The step-by-step line is the strongest thing we found** (rows 1 and 4). Training moved its effect into the model: row 4, not prompted,
   scores about the same as row 1, prompted (-0.2 [-2.7, +2.3]). Without the line the same training gains nothing we can see (row 5).
2. **The voted solution has not been shown to matter in C** (row 5 against 6: +0.7 [-0.0, +1.5]). Row 9 tests whether it is needed at all.
3. **In B the losers matter.** Pairs beat winners alone by 2.5 [+1.3, +3.7], in all three runs.
4. **B's gain is finishing, not better solving.** Pairs gain 15 points on the 658 problems the untrained model leaves without an answer,
   and nothing we can see on the 3,842 it answers (-0.8 [-2.0, +0.5]). The step-by-step prompt gains on both.
5. **C overshoots.** Row 4 writes answers twice as long as row 1 and leaves twice as many without a final answer.

## What not to claim

- Not "better than prompting". The line in the prompt does as well as our best training, and the untrained model scores 41.5 with the
  standard Minerva examples instead of ours
  (an earlier session, where our own examples gave 38.9), above row 2.
- Not "majority vote makes C work". The vote chose the 325 problems, but its answer made no difference we can see.
- Not "longer training fixed the pairs". Learning rate, votes and passes changed together since the 1-pass run (38.8, no gain).
- Not "distilling a prompt is new". It is known work and has to be cited.
- The quiz (500 problems) agrees only in part: with 3 sampled tries rows 2 and 4 gain 10 and 7 points; with one most-likely answer row 2 gains nothing.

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
- C is much shorter, but row 4's loss has stopped falling by about step 7 of 10 (0.064 to about 0.019) and its score already matches the copy it learns from
  (row 1). More of the same data has little left to teach.
- What we have not done is a second round: dream again with the trained model, vote, train. ScPO went from 17.4 to 19.7 on MATH that way.

## Where things are

| Rows | Job script (`pod/queue/`) | Scores (`results/overnight_pod/results/`) |
|---|---|---|
| 0 | `done/140_opsd2.sh` | `c2_base*.json` |
| 1 | `done/165_prompt_only.sh` | `prompt_next.json` (`prompt_same.json`: the line as the copy read it, 43.4) |
| 2, 3 | `done/170_pairs_10pass.sh` | `p10_pair_s*_b.json`, `p10_win_s*_b.json` |
| 4 | `done/150_opsd2_line.sh` | `opsd2_votedline_s*.json` |
| 5, 6, 8 | `done/140_opsd2.sh` | `opsd2_voted_s*.json`, `opsd2_outvoted_s*.json`, `opsd2_other_s*.json` |
| 7 | `done/160_opsd2_mix.sh` | `opsd2_mix_s*.json` |

Ranges: `overnight/consolidate_stats.py`. Training data: `results/overnight_pod/nights/` (`pairs2.*`, `teach6.*`).
The JSON files score all 5,000 problems, so they differ from the table by a few tenths.
