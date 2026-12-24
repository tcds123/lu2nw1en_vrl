#!/bin/bash
# After all 4 Test arms are committed: validate, freeze, representation check, write report stub.
# Idempotent; safe to rerun.
set -e
cd /data/zhuldz/lunwen
LOG=outputs/stage5_mini_benchmark/all4_run.log
mkdir -p outputs/stage5_mini_benchmark
echo "$(date '+%F %T') all4 pipeline start" >> "$LOG"
python3 scripts/stage5_mini_benchmark.py validate --r 300 >> "$LOG" 2>&1
python3 scripts/stage5_mini_freeze.py >> "$LOG" 2>&1
python3 scripts/stage5_mini_representation.py >> "$LOG" 2>&1
python3 scripts/stage5_mini_baseline.py >> "$LOG" 2>&1
python3 scripts/stage5_mini_report.py >> "$LOG" 2>&1
echo "$(date '+%F %T') all4 pipeline DONE" >> "$LOG"
