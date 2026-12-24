#!/bin/bash
# Persistent orchestrator for the 4-arm Test evaluation. Every 120s: check each arm
# process (by PID); if a process died and the arm's round is not committed, restart the
# arm (journal resumes: cached receipts are reused, no double billing; a 'reserved'
# without receipt raises StopRun -> fail-closed, orchestrator will not loop on it).
# Logs to outputs/stage5_formal_20261219/TEST_EVAL/orchestrator.log
ROOT=/data/zhuldz/lunwen
cd "$ROOT" || exit 1
OUT=$ROOT/outputs/stage5_formal_20261219/TEST_EVAL
LOG=$OUT/orchestrator.log
mkdir -p "$OUT"
declare -A PID
for a in s0 a0 a1 skillopt; do
  PID[$a]=$(pgrep -f "stage5_test_eval.py $a$" | head -1)
done
echo "$(date '+%F %T') [orch] start pids: s0=${PID[s0]} a0=${PID[a0]} a1=${PID[a1]} skillopt=${PID[skillopt]}" >> "$LOG"
while true; do
  now=$(date '+%F %T')
  all_done=1
  for a in s0 a0 a1 skillopt; do
    p=${PID[$a]}
    # done?
    if python3 -c "
import sqlite3,sys
d=sqlite3.connect('$OUT/journal_$a.sqlite')
n=d.execute('select count(*) from rounds').fetchone()[0]
sys.exit(0 if n>0 else 1)" 2>/dev/null; then
      continue
    fi
    all_done=0
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      continue
    fi
    # process gone and round not committed -> check for ambiguous reserved (unreceived) receipt
    amb=$(python3 -c "
import sqlite3
d=sqlite3.connect('$OUT/journal_$a.sqlite')
r=d.execute(\"select count(*) from calls where status='reserved'\").fetchone()[0]
print(r)" 2>/dev/null || echo 0)
    if [ "$amb" != "0" ]; then
      echo "$now [orch] arm $a has $amb reserved (ambiguous) call(s); NOT auto-restarting (manual recovery required)" >> "$LOG"
      continue
    fi
    echo "$now [orch] arm $a process gone, round not committed -> restart" >> "$LOG"
    nohup python -u scripts/stage5_test_eval.py "$a" >> "$OUT/arm_${a}_orch.log" 2>&1 &
    PID[$a]=$!
    sleep 2
  done
  if [ "$all_done" = "1" ]; then
    echo "$now [orch] ALL ARMS DONE" >> "$LOG"
    break
  fi
  sleep 120
done
