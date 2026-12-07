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
