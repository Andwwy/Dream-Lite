#!/usr/bin/env bash
# Pod job worker (RTX 4090). Runs every $O/queue/*.sh in name order that has no marker in $O/done/.
#   tmux new -d -s worker 'bash /root/Dream-Lite/pod/worker.sh'
# Jobs are copied into $O/queue (scp) or committed under pod/queue and copied by `git pull`.
O=/workspace/runs/overnight
REPO=/root/Dream-Lite
mkdir -p $O/queue $O/done $O/logs
while true; do
  [ -e $O/STOP ] && { echo "STOP found"; exit 0; }
  (cd $REPO && git pull -q --ff-only >/dev/null 2>&1 || true)
  cp -n $REPO/pod/queue/*.sh $O/queue/ 2>/dev/null || true
  job=""
  for f in $(ls $O/queue/*.sh 2>/dev/null | sort); do
    n=$(basename "$f" .sh)
    [ -e "$O/done/$n" ] || [ -e "$O/done/$n.failed" ] || { job=$f; break; }
  done
  if [ -z "$job" ]; then sleep 15; continue; fi
  n=$(basename "$job" .sh)
  echo "=== $(date -u +%H:%M:%S) start $n"
  if bash "$job" > "$O/logs/$n.log" 2>&1; then
    date -u +%H:%M:%S > "$O/done/$n"; echo "=== $(date -u +%H:%M:%S) done $n"
  else
    date -u +%H:%M:%S > "$O/done/$n.failed"; echo "=== $(date -u +%H:%M:%S) FAILED $n"; tail -15 "$O/logs/$n.log"
  fi
  grep -h '^RESULT ' "$O/logs/$n.log" | tail -5
done
