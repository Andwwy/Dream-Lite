# Held-out test of gold OPSD (clip 0, lr 2e-5): the step-10 checkpoint, chosen before looking at any
# MATH-500 score (every OPSD run peaked on dev by step 10-20, then faded). Base and step 10 on MATH-500,
# then a paired McNemar test on the 500 problems.
source "$(dirname "$0")/../lib.sh"
eval_model b0_t4 $BASE math500
t=opsd_gold30_clip0_lr2e5_s0_step10
[ -d "$M/$t" ] || $PY -m dreamlite.merge --adapter "$R/adapters/opsd_gold30_clip0_lr2e5_s0.step10.pt" --out "$M/$t"
eval_model "$t" "$M/$t" math500
rm -rf "$M/$t"
$PY - "$R/outputs/b0_t4.math500.jsonl" "$R/outputs/$t.math500.jsonl" <<'PYEOF'
import json, sys
from math import comb
b, t = ([json.loads(l) for l in open(f) if l.strip()] for f in sys.argv[1:3])
won = sum(y["correct"] and not x["correct"] for x, y in zip(b, t))
lost = sum(x["correct"] and not y["correct"] for x, y in zip(b, t))
n = won + lost
p = min(1.0, 2 * sum(comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1.0
print("RESULT " + json.dumps(dict(tag="mcnemar_math500_step10_vs_b0", won=won, lost=lost, p_exact=round(p, 4))))
PYEOF
