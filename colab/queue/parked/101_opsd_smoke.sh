# OPSD smoke test: 3 steps of 8 rollouts with the gold reference. Checks memory and time per step
# on this GPU before the real runs (no evaluation).
source "$(dirname "$0")/../lib.sh"
$PY -m dreamlite.opsd --ref gold --tag opsd_smoke --out $R/smoke --steps 3 --batch 8 --save_every 0
# show the per-step lines and the training summary in the worker output
sed 's/^/RESULT /' $R/smoke/logs/opsd_smoke.steps.jsonl
$PY -c "import json; print('RESULT', json.dumps(json.load(open('$R/smoke/results/opsd_smoke.json'))['train']))"
