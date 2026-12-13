# MATH-500 Qualitative Error Analysis (100 Sampled Errors: Before vs. After Sleep)

**Benchmark:** `HuggingFaceH4/MATH-500` (500 problems, Levels 1–5)  
**Before Sleep:** `b0_l4` — `Qwen3-1.7B-Base` greedy (`35.0%` acc, `325` errors, `59` `no_answer`)  
**After Sleep:** `big57_100k_s0` — Dream-Lite 5–7/8 vote-filtered LoRA, `100k` tokens, seed 0 (`39.8%` acc, `301` errors, `39` `no_answer`; L4 `bf16`)  
**Sampling:** Deterministic uniform random sample without replacement (`seed=42`): **50 before-sleep errors** (from 325) + **50 after-sleep errors** (from 301) = **100 labeled errors**.  
**Artifact:** Full per-item labels, gold answers, predictions, and 1-line rationales are saved in [`error_analysis_100.json`](error_analysis_100.json).  
**Labeling Note:** Categories were assigned via LLM-assisted inspection against the official MATH-500 gold solutions, with automated assertions enforcing exact consistency between `pred=None` and `{no_answer, format_or_parser}`. Teammates can spot-check any item directly in `error_analysis_100.json`.

---

## 1. Executive Summary

The qualitative 100-error audit independently confirms our quantitative conclusion: **short-budget Dream-Lite SFT does not teach new mathematical reasoning; it primarily reduces decoding loops and adds missing `\boxed{}` formatting.**

1. **Substantive math errors (`wrong_plan + arithmetic + misread`) did not decrease.** Their share of remaining errors *increased* from **78% (39/50)** before sleep to **90% (45/50)** after sleep. Scaling to the full 500-problem set (`325 → 301` total errors), estimated `wrong_plan` errors stayed flat (`~150 → ~157`) and `arithmetic` errors stayed flat (`~78 → ~72`).
2. **Non-answering failures dropped sharply (`22% → 10%` of sampled errors; `59 → 39` across all 500 problems).** Infinite repetition loops (`no_answer`) fell from **16% → 6%** (`-10 pp`) in our sample.
3. **Half of all `no_answer → correct` recoveries across the full MATH-500 set were already solved correctly before sleep.** Exhaustive inspection of all 10 `W(no_ans) → R` flips in `big57_100k_s0` shows:
   - **5/10** (`idx 70, 73, 227, 266, 384`) were already mathematically right in `b0_l4` verbatim and merely gained `\boxed{}` after sleep;
   - **3/10** (`idx 150, 209, 283`) broke out of an infinite repetition loop;
   - **1/10** (`idx 376`) fixed an actual algebra sign error;
   - **1/10** (`idx 25`) was a comma-list grader false positive (`pred='1,3,5,7,9'` vs `gold='1,-2'`).
4. **Persistent failure modes survive sleep unchanged.** All 5 problems that randomly fell into *both* the before- and after-sleep samples (`idx 102, 197, 240, 279, 482`) failed in the exact same category before and after sleep.

---

## 2. Error Category Distribution (n = 50 Before vs. n = 50 After)

We expand our proposal's 3-category rubric (*wrong plan*, *arithmetic*, *misread*) into 5 mutually exclusive categories so that runaway repetition loops (`no_answer`) and unboxed-but-correct solutions (`format_or_parser`) are clearly separated from substantive math errors:

| Category | Definition | Before Sleep (`b0_l4`, n=50) | After Sleep (`big57_100k_s0`, n=50) | Δ (After − Before) | Est. Pop. Count (325 → 301) |
|---|---|---:|---:|---:|---:|
| **Wrong plan / reasoning** | Wrong formula/setup, invalid deduction, missed case or extraneous root | 23 (46%) | 26 (52%) | +6 pp | 150 → 157 |
| **Arithmetic / algebra slip** | Valid plan/setup; slip in calculation, simplification, sign, base, or mod arithmetic | 12 (24%) | 12 (24%) | 0 pp | 78 → 72 |
| **Misread / dropped constraint** | Misread problem statement/diagram, dropped constraint (e.g. $n>1$), or answered wrong quantity | 4 (8%) | 7 (14%) | +6 pp | 26 → 42 |
| **No answer (repetition loop)** | Degenerate repetition loop hitting the 1024-token cap without emitting `\boxed{}` | 8 (16%) | 3 (6%) | **−10 pp** | 52 → 18 |
| **Format / unboxed correct** | Reached the exact right answer in prose/LaTeX, but omitted `\boxed{}` | 3 (6%) | 2 (4%) | −2 pp | 20 → 12 |
| **Total** | | **50 (100%)** | **50 (100%)** | | **325 → 301** |

*Note:* Grouping into the proposal's original 3 substantive categories + non-boxed failures: substantive reasoning/calculation/reading errors rose from **78% → 90%** of errors, while non-boxed failures (`pred=None`) fell from **22% → 10%** (matching the exact full-500 drop from `59/325 = 18.2%` to `39/301 = 13.0%`).

---

## 3. Which Before-Sleep Errors Get Fixed — and What Regresses?

### 3.1 Fix Rate of `b0_l4`'s 50 Sampled Errors After Sleep (`big57_100k_s0`)

| Before-Sleep Category | Fixed After Sleep | Fix Rate | Notes |
|---|---:|---:|---|
| Format / unboxed correct | 2 / 3 | **66.7%** | `idx 73` (`3\sqrt{3}/4`) and `idx 227` (`C`) simply gained `\boxed{}` |
| Arithmetic / algebra slip | 3 / 12 | 25.0% | Small calculation noise flips both ways |
| No answer (repetition loop) | 1 / 8* | 12.5%* | 5/8 stopped looping and boxed an answer, but 4/5 were wrong and the 1 marked right (`idx 25`) is a grader quirk |
| Wrong plan / reasoning | 2 / 23 | **8.7%** | Conceptual/methodological errors almost never resolve |
| Misread / dropped constraint | 0 / 4 | **0.0%** | Diagram/constraint misreads persist identically |

### 3.2 Regressions (`R → W`) Among Dream's 50 Sampled Errors

Of the 50 sampled after-sleep errors, **7 (14%) were regressions** on problems `b0_l4` originally solved *correctly* (`idx 196, 208, 212, 223, 253, 337, 394` — 2 arithmetic, 2 misread, 2 wrong plan, 1 new repetition loop). Across all 500 problems, this mirrors the high churn in all three fine-tuned arms:

| Arm (Seed 0, L4 `bf16`, `100k` tokens) | MATH-500 Acc | `R → R` | `R → W` (Regressions) | `W(ans) → R` | `W(no_ans) → R` | `W → W` | `no_answer` (59 →) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `big57_100k_s0` (Dream 5–7/8) | 39.8% | 147 | 28 | 42 | 10 | 273 | 39 (`-40` fixed, `+20` new) |
| `bigany_100k_s0` (Format-only control) | 36.8% | 137 | 38 | 37 | 10 | 278 | 40 (`-38` fixed, `+19` new) |
| `b3_100k_s0` (Real MATH Qs, 94.5% acc) | 38.4% | 143 | 32 | 38 | 11 | 276 | 47 (`-38` fixed, `+26` new) |

---

## 4. Breakdown by MATH Difficulty Level (Full 500)

| Difficulty | $n$ | `b0_l4` Acc (`no_ans`) | `big57_100k_s0` Acc (`no_ans`, Δ) | `bigany_100k_s0` Acc | `b3_100k_s0` Acc |
|---|---:|---:|---:|---:|---:|
| Level 1 | 43 | 65.1% (1) | 69.8% (2, +4.7) | 67.4% | 69.8% |
| Level 2 | 90 | 53.3% (10) | 64.4% (4, +11.1) | 57.8% | 61.1% |
| Level 3 | 105 | 45.7% (10) | 45.7% (6, +0.0) | 46.7% | 50.5% |
| Level 4 | 128 | 28.1% (14) | 34.4% (16, +6.2) | 31.2% | 32.0% |
| Level 5 | 134 | 11.2% (24) | 14.2% (11, +3.0) | 10.4% | 9.7% |

On Level 5 problems, `wrong_plan` dominates both before (`16/23` sampled L5 errors = 70%) and after (`12/18` = 67%) sleep, while `no_answer` loops drop by more than half (`24 → 11` across all 134 L5 problems).

---

## 5. Concrete Illustrative Examples for the Paper

1. **Format recovery (`format_or_parser → correct`, `idx 70`, L2 Number Theory):**
   - *Before (`b0_l4`):* `We have $58_9 - 18_9 = 40_9.$` *(pred=`None`, marked wrong)*
   - *After (`big57_100k_s0`):* `We have $58_9 - 18_9 = 40_9.$  Therefore, the answer is $\boxed{40_9}.$` *(marked right)*
   - Identical pattern on `idx 73` (`3\sqrt{3}/4`), `idx 227` (`(C)`), `idx 266` (`33/100`), and `idx 384` (`15x-80`).
2. **Loop recovery (`no_answer → correct`, `idx 283`, L3 Prealgebra):**
   - *Before (`b0_l4`):* Stuck repeating `= (37/8 * 8/37)^55 = (37/8 * 8/37)^55 = ...` until hitting the 1024-token limit.
   - *After (`big57_100k_s0`):* Evaluates cleanly to `1^{55} = \boxed{1}`.
3. **Persistent conceptual failure (`wrong_plan → wrong_plan`, `idx 482`, L5 Number Theory):**
   - Problem asks for the probability that the reciprocal of a random odd integer $< 2010$ terminates in decimal (requires powers of 5: `5/1005 = 1/201`).
   - *Before (`b0_l4`):* Claimed odd terminating reciprocals are powers of 2 (`pred=1025`).
   - *After (`big57_100k_s0`):* Excluded multiples of 2 and 3 instead of restricting to powers of 5 (`pred=7`).
4. **SFT regression (`correct → wrong`, `idx 196`, L1 Algebra):**
   - Problem: `$441 + 2(21)(19) + 361 = x$` (`(21+19)^2 = 1600`).
   - *Before (`b0_l4`):* Solved correctly (`1600`).
   - *After (`big57_100k_s0`):* Miscomputed `2(21)(19) = 822` instead of `798`, outputting `\boxed{1624}`.

---

## 6. Methodological Caveat (Grader Edge Case)

Exhaustive inspection of comma-separated answers (`pred != gold` with `correct=True`) turned up **1** false positive in `b0_l4` (`idx 456`: `pred='-2'` vs `gold='-2,1'`) and **2** in `big57_100k_s0` (`idx 25`: `pred='1,3,5,7,9'` vs `gold='1,-2'`; `idx 456`: `pred='-2'` vs `gold='-2,1'`). That affects at most `0.2–0.4%` (`1–2/500`) and does not alter any benchmark conclusion, but is worth noting in the paper's Limitations section.
