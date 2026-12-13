# Colab Pro L4 (`bf16`) Report: Prompt-Mismatch Check, Same-Stack `B3` vs. Dreaming, and `Qwen3-0.6B-Base`

Run on Google Colab Pro (`NVIDIA L4`, 24 GB, `bfloat16`, `vLLM`) on Dec 8–12, 2026 (`vincent/matched-prompt` branch). Every comparison is paired against a base model (`b0_colab`, `b0_l4`, `b0_06b`) evaluated on the exact same hardware and software stack.

## Executive Summary
1. **Stage 1 (`NEXT.md` prompt-mismatch hypothesis): FALSIFIED.** Training with the exact 4-shot evaluation prompt (`--matched_prompt`) does **not** rescue gold LoRA (`B2`, `-2.6` to `-4.5` dev) or stop the own-greedy null control from degrading reasoning (`ans Δ = -4.7` at `80k` sol tokens, `-13.0` at `550k` sol tokens). Stopping before Stage 2 saved ~9 GPU-hours.
2. **Same-stack `100k` comparison (`B3` vs. Dreaming vs. Format-only control, `Qwen3-1.7B-Base`):** All three arms are statistically indistinguishable on MATH-500 (`37.2–38.0%`), GSM8K (`74.2–74.5%`), and MMLU (`64.1–64.3%`, zero forgetting). Even on *real* MATH train questions (`B3`, `94.5%` verified label accuracy), 100% of the MATH-500 gain comes from finishing previously unanswered problems (`+12.0` unanswered vs. `-0.7` answered). Closes the missing `MMLU` cell for the format-only control (`64.1 ± 0.3`, `-0.10`).
3. **`Qwen3-0.6B-Base` generalization check:** Every failure mode replicates at smaller scale and worsens. Majority-vote yield drops in half (`7.0%` kept vs. `14.9%` on `1.7B`; `92.4%` no majority). Although test-time voting (`B1`) still adds `+6.8` on MATH-500 and `+5.3` on GSM8K, `100k` dreaming overlaps the format-only control on MATH-500 (`26.7 ± 1.5` vs. `25.6 ± 1.1`) while dropping GSM8K by `-8.4` points (`63.5 → 55.1`), and `1M`-token dreaming crashes both MATH-500 (`-3.4`, `ans Δ = -26.0`) and GSM8K (`-14.2`).

---

## 1. Stage 1: Matched 4-Shot Training Prompt (`Qwen3-1.7B-Base`, `dev` + `gsmdev`)
Anchor `b0_colab`: `dev = 46.20%` (`no_answer = 45`), `gsmdev = 82.40%`.  
Training uses `--matched_prompt` (`max_len = 2048`, `batch_tokens = 4000`, `grad_accum = 4`, `lr = 1e-4`, `warmup = 30`, rank 16, 4 few-shot examples excluded from `gold`). Budgets `80k` and `550k` labeled solution tokens match the prior `100k` and `700k` total-token doses.

| Config | Seeds | Steps | Sol Tokens | `dev` (%) | vs `b0_colab` | `ans Δ` (of 455) | `unans` (of 45) | `gsmdev` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_colab` (base, greedy) | 1 | — | — | `46.2` | — | — | — | `82.4` |
| `mp_null_80k` (own greedy) | 3 | 29 | 82,242 | `46.4 ± 0.5` | `+0.2` | `-4.7` | `+5.7` | `85.5 ± 0.9` |
| `mp_null_550k` (own greedy) | 3 | 189 | 550,707 | `44.3 ± 0.8` | `-1.9` | `-13.0` | `+3.3` | `84.1 ± 0.5` |
| `mp_gold_80k` (`B2` gold) | 3 | 21 | 81,746 | `41.7 ± 0.9` | `-4.5` | `-26.3` | `+3.7` | `77.7 ± 1.1` |
| `mp_gold_550k` (`B2` gold) | 3 | 143 | 552,002 | `43.6 ± 1.7` | `-2.6` | `-17.3` | `+4.3` | `75.7 ± 0.4` |

**Takeaway:** Prompt mismatch is **not** why SFT failed. Even with an identical 4-shot prompt, higher-dose SFT on the model's own greedy completions over-sharpens (loss `0.15 → 0.037`) and loses `13` answered dev problems; gold SFT (`B2`) drops even harder (`-4.5` dev at `80k`, with `no_answer` jumping from `45` to `83–112`).

---

## 2. Same-Stack `100k` Comparison: `B3` vs. Dreaming vs. Format Control (`Qwen3-1.7B-Base`)
All arms use the winning `100k`-token recipe (`--budget_tokens 100000 --batch_tokens 3000 --lr 1e-4 --warmup 30 --rank 16`, standard 0-shot training prompt matching `POD_REPORT.md`, 3 seeds each).  
`B3` rehearse (`b3_l4`, 7,000 real MATH train questions, `k = 8`, `seed = 0`): `1,483` kept (`21.2%`), `2,966` pairs, **`94.5%` verified majority-label accuracy** (`89.1%` at 5/8, `95.6%` at 6/8, `99.2%` at 7/8, `100.0%` at 8/8), curated with `--first_match --per_problem 2`.

| Arm | Seeds | MATH-500 (%) | vs `b0_l4` | `ans Δ` / `unans` (of 59) | GSM8K (%) | MMLU (%) | `Δ` MMLU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b0_l4` (base, greedy) | 1 | `35.0` | — | — | `72.6` | `64.2` | `0.00` |
| `bigany_100k` (format-only, votes ignored) | 3 | `37.2 ± 0.9` | `+2.2` | `+0.3` / `+10.7` | `74.4 ± 0.2` | `64.1 ± 0.3` | `-0.10` |
| `big57_100k` (dreaming, invented Qs) | 3 | `38.0 ± 1.6` | `+3.0` | `+1.7` / `+13.3` | `74.5 ± 0.1` | `64.1 ± 0.3` | `-0.10` |
| `b3_100k` (real MATH train Qs) | 3 | `37.3 ± 1.6` | `+2.3` | `-0.7` / `+12.0` | `74.2 ± 0.4` | `64.3 ± 0.2` | `+0.13` |

**Takeaway:** Real questions (`B3`), invented questions (`Dreaming`), and random boxed solutions (`Format-only`) perform identically across every benchmark and cause zero MMLU forgetting (`±0.1%`). The failure is therefore not unique to invented problems—SFT self-improvement itself fails to improve reasoning at 1.7B scale.

---

## 3. Secondary Model-Size Check (`Qwen3-0.6B-Base`)
One dream night generated and rehearsed natively by `Qwen3-0.6B-Base`:
- **Imagine (`--stop_par`, `seed = 0`):** `5,600` prompts → `5,343` valid (`95.4%` yield, `57` cut off, `188` duplicates, `7` test overlap); first `4,000` used.
- **Rehearse (`k = 8`, `seed = 0`):** **`281` of `4,000` kept (`7.0%`)**, `562` pairs; `24` unanimous (`0.6%`); **`3,695` (`92.4%`) had no majority** (`agree <= 4`); `13.5%` hit the 1,024-token cap.
- Format-only control (`dream06b.any.jsonl`) matched the exact kept problem count (`281` problems, random answered samples, votes ignored), both curated with `--first_match --per_problem 2`.

| Arm (`Qwen3-0.6B-Base`) | Seeds | Budget | MATH-500 (%) | `ans Δ` / `unans` (of 75) | GSM8K (%) | MMLU (%) | `Δ` MMLU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b0_06b` (base, greedy) | 1 | — | `25.6` | — | `63.5` | `53.1` | `0.00` |
| `b1_06b` (majority vote, `k = 8`) | 1 | — | `32.4` (`+6.8`) | — | `68.8` (`+5.3`) | — | — |
| `fmt06b_100k` (format-only) | 3 | 100k (0.48 ep) | `25.6 ± 1.1` | `-4.3` / `+4.3` | `56.8 ± 1.9` | `52.4 ± 0.5` | `-0.67` |
| `dream06b_100k` (dreaming 5–7/8) | 3 | 100k (0.73 ep) | `26.7 ± 1.5` | `+1.3` / `+4.3` | `55.1 ± 1.6` | `52.9 ± 0.2` | `-0.23` |
| `dream06b_1M` (dreaming high-dose) | 1 | 1M (7.19 ep) | `22.2` (`-3.4`) | `-26.0` / `+9.0` | `49.3` (`-14.2`) | `52.2` | `-0.90` |

**Takeaway:** Shrinking from `1.7B` to `0.6B` confirms the exact same pattern—and magnifies the failure. Even with `<1` epoch of training (`100k` tokens), dreaming drops GSM8K by `-8.4` points while adding only noise on MATH-500 (`+1.1 ± 1.5`), and high-dose training collapses both MATH-500 (`-26` answered problems) and GSM8K (`-14.2`).

## Files in This Folder
- `stage1/results/*.json` (13 runs: `b0_colab` + 4 matched-prompt arms × 3 seeds)
- `compare100k/results/*.json` (11 runs: `b0_l4`, `b3_l4` rehearse, + `bigany`/`big57`/`b3` × 3 seeds)
- `qwen06b/results/*.json` (10 runs: `b0_06b`, `b1_06b`, `dream06b` imagine/rehearse, + `fmt06b`/`dream06b` × 3 seeds + `dream06b_1M`)
- Per-example `outputs/` are git-ignored (kept locally and on Google Drive for qualitative error analysis).
