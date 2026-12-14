# Dev scores of the gold OPSD run (111) at steps 10, 20 and 40. The runtime died after step 49: mean rollout
# length grew 266 -> 600-890 tokens and 35-69% of rollouts hit the 1,024 cap. Its step-40 resume state stays in
# Drive (adapters/opsd_gold50_s0.state.pt) in case we continue it later.
source "$(dirname "$0")/../lib.sh"
for n in 10 20 40; do
  t=opsd_gold50_s0_step$n
  [ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$R/adapters/opsd_gold50_s0.step$n.pt" --out "$M/$t"
  eval_model "$t" "$M/$t" dev
  rm -rf "$M/$t"
done
