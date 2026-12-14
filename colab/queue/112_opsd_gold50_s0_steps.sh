# Dev scores of the gold OPSD run (111) at steps 10 and 20. 111 was stopped at step 25: mean rollout
# length had grown 266 -> 736 tokens and 53% of rollouts hit the 1,024 cap. Its resume state stays in
# Drive (adapters/opsd_gold50_s0.state.pt) in case we continue it later.
source "$(dirname "$0")/../lib.sh"
for n in 10 20; do
  t=opsd_gold50_s0_step$n
  [ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$R/adapters/opsd_gold50_s0.step$n.pt" --out "$M/$t"
  eval_model "$t" "$M/$t" dev
  rm -rf "$M/$t"
done
