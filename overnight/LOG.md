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
