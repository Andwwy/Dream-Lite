# Finishing-targeted set (big.run): dreamed problems where base greedy gave no answer, trained on the
# model's own finished samples with votes ignored. One configuration, fixed beforehand (see POD_LOG,
# 2026-12-13), 8 seeds at the 100k-token dose, compared with big57_100k (recipe) and bigany_100k (control).
source /root/Dream-Lite/pod/lib.sh

# Same software stack as 2026-12-07? Re-run base on dev and compare with the stored outputs.
rm -f $O/results/b0_chk.json
eval_model b0_chk "$BASE" dev
$PY - "$O" <<'PYEOF'
import json, sys
O = sys.argv[1]
L = lambda p: [json.loads(l) for l in open(p) if l.strip()]
a, b = L(f"{O}/outputs/b0_pod.dev.jsonl"), L(f"{O}/outputs/b0_chk.dev.jsonl")
print("STACK " + json.dumps(dict(n=len(a), text_differs=sum(x["text"] != y["text"] for x, y in zip(a, b)),
                                 pred_differs=sum(x["pred"] != y["pred"] for x, y in zip(a, b)),
                                 correct_differs=sum(x["correct"] != y["correct"] for x, y in zip(a, b)),
                                 acc_then=100 * sum(x["correct"] for x in a) / len(a),
                                 acc_now=100 * sum(y["correct"] for y in b) / len(b))), flush=True)
PYEOF

for s in 0 1 2 3 4 5 6 7; do
  SETS=dev,gsmdev,math500,gsm8k,mathtest NOTE="finishing-targeted set (greedy no-answer problems, any finished sample), 100k tokens, seed $s" \
    train_dev bigrun_100k_s$s $O/nights/big.run.jsonl --budget_tokens 100000 --seed $s
done
