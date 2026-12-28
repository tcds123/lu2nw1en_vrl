#!/bin/bash
# Evolver-AR: 等 AR1 Val53 完成 → 阶段D 配对判定(恢复后规则: 点估计严格改善) → 若晋升则 Test106×3
# 不启动/不重启 AR1 评测(由外部已运行进程完成); 只读取 AR1 jsonl.
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true
source scripts/flash_study/flash_env.sh
OUT=outputs/flash_thinking_study_20261216/evolve_v2
J="$OUT/AR1_val53_32768.jsonl"
LOG="$OUT/AR1_val53_chain.log"
echo "[$(date '+%F %T')] chain started, waiting for $J == 53 rows" >> "$LOG"
while :; do
  n=$(grep -c . "$J" 2>/dev/null || echo 0)
  if [ "$n" -ge 53 ]; then break; fi
  sleep 60
done
# 等 unified_eval 进程退出(写完 summary)
for i in $(seq 1 30); do
  pgrep -f "unified_eval_3arm.py --arm AR1 " >/dev/null || break
  sleep 20
done
echo "[$(date '+%F %T')] AR1 rows=$(grep -c . "$J"); running stage D evaluator" >> "$LOG"
python3 -I scripts/flash_study/evolver_ar_stageD_eval.py >> "$LOG" 2>&1
PROMOTED=$(python3 - <<'PY'
import json
try:
    r=json.load(open("outputs/flash_thinking_study_20261216/evolve_v2/evolver_ar_stageD_report.json"))
    print("1" if "AR1" in r.get("promoted_labels",[]) else "0")
except Exception as e:
    print("0")
PY
)
echo "[$(date '+%F %T')] promoted(AR1)=$PROMOTED" >> "$LOG"
if [ "$PROMOTED" = "1" ]; then
  echo "[$(date '+%F %T')] AR1 promoted -> freeze + Test106x3" >> "$LOG"
  bash scripts/flash_study/run_evolver_ar_stageE.sh outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md AR1 >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] STAGE_E_DONE" >> "$LOG"
else
  echo "[$(date '+%F %T')] AR1 not promoted -> keep parent, no Test106" >> "$LOG"
fi
echo "[$(date '+%F %T')] chain done" >> "$LOG"
