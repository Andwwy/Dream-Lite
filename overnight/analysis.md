# Night-1 data analysis (dream_s0_n1, Qwen3-1.7B-Base)

[M] = measured on disk (script in `overnight/analysis/`), [H] = hand judgement by the analyst agent on a
fixed sample, [G] = guess. All CPU, no model was run. The [M] numbers in section 0 and the `curate.py`
counts were re-run and match; the [H] labels were not double-checked.

## 0. Headline: the dev-stopped gain is mostly "learning to finish with a box" [M]
`gain_split.py`: B0 gives no answer on 65 of the 500 MATH-500 problems (runaway text, never boxes; 0 right).
Change vs B0, split into those 65 and the other 435:

| run | MATH-500 | on B0-no-answer (65) | on the rest (435) |
|---|---|---|---|
| dream dev-stopped | 39.0 | +12 | +6 |
| dream full budget | 34.0 | +15 | **-22** |
| dream + replay | 34.8 | +15 | -18 |
| B3 dev-stopped s0/s1/s2 | 38.6/39.2/39.4 | +15/+16/+20 | +1/+3/+0 |
| B3 full s0/s1/s2 | 36.2/35.8/37.2 | +9/+17/+17 | -5/-15/-8 |
| B2 gold LoRA s0/s1/s2 | 35.8/34.8/37.2 | +12/+11/+11 | -10/-14/-2 |

(Counts are problems, not points: +12 problems = +2.4 points.) Every fine-tune, gold or self-labelled, gets
+9 to +20 from problems B0 never finished. Only dev-stopped runs avoid losing on the problems B0 already
answered, and even they gain just +0 to +6 there (at most 1.2 points). Full-budget dreaming really does damage
reasoning: -22 on answered problems. GSM8K tells the same story: of the -8.6, 106 of the lost answers
(894 to 788) come from outputs with no box, so this is reasoning loss, not answer extraction (`eval_outputs.py`).

## A. Training targets (1,188 pairs, 594 problems) [M] (`targets.py`)
- **Text after the sentence with the last `\boxed{}`: 610 / 1188 (51.3%)**, 33,283 chars, about 9.4% of all target chars.
  - 530 solutions (44.6%) end in a MetaMath-style `The answer is: X` (or `. The answer is X`).
  - **38 (3.2%) are chat-prompt leaks**: `\nYou are a helpful assistant, who always provide explanation. Think like you
    are answering to a five year old.` (sometimes followed by a second solution).
  - 34 are commentary or checking ("Note: ...", "To check your work ... ```python"), 1 is a new `# Problem:`, 4 are a stray `.`.
  - No kept solution ends mid-word. The `...$Th` case is `\boxed{1}.$The answer is: 1`, a complete restatement,
    not a cut. But half of the targets teach "after the box, keep writing", and `encode` then puts EOS after that text.
- More than one `\boxed`: 58 / 1188 (48 with 2, 10 with 3 to 10). These are multi-part answers, repeated answers, or a
  digression followed by a second box (16 solutions, 10.9k chars; removed by `--first_match`).
- Length (chars): median 232, p10 115, p90 521, max 3,843; 247 are ≤150 chars. Identical duplicate pairs: 2. No
  complete box: 0. 5 contain `[asy]`, 7 code fences, 7 contain `Solution:`.
- The majority answer is a small integer {0,1,2,3} for 19% of kept problems (1 alone: 38 times); 70% are integers.

## B. Hand quality check [H] (`sample.py`, labels in `labels_kept60.json`, seed 0)
**Kept (agree 5-7), n=60**
- Ill-posed: **6/60 (10%)**: contradictory premises (#14, domain [0,3] stated as (-inf,a]; #55, 2-3i root of x²+bx+8
  is impossible), underdetermined (#37, #39 "average of x and y" when only x=y follows), gibberish (#51), or a
  self-defeating question (#59). The majority answer on these is meaningless, yet 5-7 of 8 samples agreed on it.
- Majority wrong on a well-posed problem: **2/54 (4%)** (#25 gcd with 18 = 3: said 99, true 93; #38: said 900,
  true 3,037,500). This matches B3's measured 95% label accuracy at agree 5-7.
- **Trivial (≤2 routine steps, roughly MATH level 1-2): 45/60 (75%).** Only 9/60 are non-trivial and well-posed,
  and **2 of those 9 have the wrong label**. So the labels are wrong most often exactly where there is something to learn.
- Patterns: GSM-style one-step word problems (about 7/60), degenerate questions ("smallest cube root of a positive
  integer" = 1; "max gcd of 20 and 30"), redundant or irrelevant conditions, unsimplified answers (`\sqrt{24}`).

**Unanimous (agree 8, excluded), n=30**: 1 ill-posed (#26 `-2 ≥ x ≤ 3`), 2 with minor wording slips; 29/30 correct;
30/30 trivial. Nothing would be gained by adding them, except format.
**Agree 3-4 (excluded), n=30**: **14/30 ill-posed (47%)**; of the 16 well-posed, the majority is right on 9 and
wrong on 7 (56% right; B3 calibration gives 51-71%). Widening the band to 4 would add mostly noise.

## C. Distribution [M] (`distribution.py`; topics come from a keyword heuristic that agrees with true MATH subject only 56% of the time, so treat them as rough)
| set | n | median chars | p90 | no LaTeX | [asy] | algebra / geometry / word-other |
|---|---|---|---|---|---|---|
| MATH train | 7500 | 148 | 421 | 23% | 9.4% | 22 / 26 / 14% |
| all dreamed | 4000 | 160 | 349 | 20% | 2.4% | 22 / 29 / 15% |
| kept 5-7 | 594 | **121** | 258 | 24% | 1.0% | 29 / 22 / 21% |
| unanimous | 119 | 96 | 172 | 25% | 0.8% | 32 / 24 / 16% |
- The filter selects shorter, simpler problems: kept rate is 23% / 14% / 8% by problem-length tercile, and mean
  agreement is 3.42 / 2.69 / 2.23. Kept leans toward algebra and word problems and away from geometry (keep rate
  11% vs 19-20%). For scale, MATH median chars by level: L1 80, L2 111, L3 125, L4 151, L5 211; 31% of MATH train is level 5.
- Length is **not** a usable difficulty filter for dreams [H]: in the sample, trivial problems have median 119 chars,
  non-trivial 100, ill-posed 156. A ≥150-char rule keeps 0 of the 9 non-trivial problems.
- Leak [M]: 3 dreamed problems (2 kept) are verbatim MATH **dev** problems, because `imagine` only deduplicates
  against the 7,000 train problems. Dev is used for early stopping. The effect is small but real.
- The kept set is easier than MATH (75% trivial by hand; shorter than MATH L3 by median), with 10% ill-posed plus
  4% wrong labels on well-posed problems, concentrated in the hard ones.

## D. `dreamlite/curate.py`
`python -m dreamlite.curate IN OUT [--per_problem 1|2] [--max_chars N] [--first_match] [--no_trim]`.
It trims after the sentence that holds the last balanced `\boxed{}`, and when the box sits inside `\[ \]`, `$$` or
`\begin..\end`, it ends at the closing marker. It then drops pairs without a box, exact duplicates, solutions over
`--max_chars`, and anything past the per-problem cap. Night 1 → `dream_s0_n1.kept.clean.jsonl`: 1188 → 1186 pairs,
610 trimmed, 33,283 chars removed, 2 duplicates. After cleaning, 0 solutions have trailing text. `--first_match`
trims 620 (44,231 chars).

## E. Experiments for the GPU loop (ranked)
For every run that has MATH-500 outputs, also report `python overnight/analysis/gain_split.py` (gain on
B0-answered problems): it is the only part of MATH-500 where reasoning, not termination, is being measured.
On dev the same split can be made from the per-example outputs.

1. **Clean targets, same night, 1 pass and full budget.**
   `python -m dreamlite.curate results/dream/nights/dream_s0_n1.kept.jsonl results/dream/nights/dream_s0_n1.kept.fm.jsonl --first_match`
   Why: 51% of targets carry post-answer text, including 38 chat-prompt leaks [M]. Confirm: at full budget, the GSM8K
   drop shrinks well below -8.6 and "The answer is:" in MATH outputs falls toward B0's level.
   Refute: the numbers barely move. [G] Expect a small effect, because the tails are short and the extractor ignores them.
2. **Fewer passes through more dreams.** Run imagine+rehearse with `--n 16000` (about 2,400 kept problems at
   the measured 15% rate), curate `--first_match`, full budget (about 2.6 passes instead of 10.6).
   Why: the damage comes with passes (dev 47.2 → 39.2 over 10 passes; -22 on answered problems) [M].
   Confirm: full budget ≥ the 1-pass night-1 result, with a non-negative gain on answered problems.
   Refute: degradation persists at about 2.6 passes, which would mean the content of the dreams is harmful in itself.
3. **Format-only control.** Rule: keep only pairs whose problem has `agree == 7` in `all.jsonl` (161 problems, the
   easiest kept tier), 1 pass. Better still, change `rehearse` to save all 8 samples, then train on 1 random boxed sample
   per problem regardless of votes. Why: most dev-stopped gain sits on the 65 B0-no-answer problems, and B2, B3 and
   dreaming all show it [M]. Confirm the format hypothesis: about the same MATH-500 gain as the full kept set.
   Refute: clearly less gain, which would mean the 5-7 vote filter itself carries signal.
4. **Do not widen the band to agree 3-4, and do not filter by length.** [H] 47% ill-posed and 7/16 wrong at 3-4;
   length does not track difficulty. If tried anyway: rule `agree in (4,5,6,7)`, expect a worse score on answered problems.
5. **Harder dreams.** Rule: in `imagine`, sample the 4 seed problems only from MATH train level 4-5 (a one-line
   filter on `train`). Why: 75% of kept problems are trivial [H], and the filter favours short and easy ones [M].
   Confirm: kept problems longer, keep rate lower, gain on answered problems > +6. Refute: mostly ill-posed
   output, i.e. the keep rate collapses and samples look like the agree 3-4 set. [G]
6. **One solution per problem.** `curate.py ... --first_match --per_problem 1`. Two near-identical solutions per
   trivial problem push toward memorization (loss 0.03) [G]. Run it only together with item 2, otherwise passes double.

Minor: deduplicate dreamed problems against MATH dev in `imagine` (3 leaks) [M].
