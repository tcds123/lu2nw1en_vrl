#!/bin/bash
cd /data/zhuldz/lunwen
OUT=outputs/rq3/glm-5.2/formal_test_20261211
ROUTED=outputs/rq3/_gate_study/glm_arms/routed_traj_v2/run_20261210_234854/best_skill.md
while kill -0 46577 2>/dev/null; do sleep 30; done
echo "[chain] soft exited $(date)" >> $OUT/chain.log
tail -1 $OUT/soft.launch.log >> $OUT/chain.log
python3 -u scripts/rq3_run_eval_test_s0.py --model glm-5.2 --arm skillopt \
  --skill $ROUTED --out-dir $OUT/routed --max-tokens 16384 --stream 1 --thinking-off 1 --workers 4 --rpm 12 \
  > $OUT/routed.launch.log 2>&1
echo "[chain] routed exited $(date)" >> $OUT/chain.log
tail -1 $OUT/routed.launch.log >> $OUT/chain.log
