#!/bin/bash
cd /data/zhuldz/lunwen
source lunwen/bin/activate
nohup python3 -I scripts/flash_study/weekend_complement_orchestrator.py \
  > outputs/weekend_20261226/livemath/orchestrator.log 2>&1 &
echo $! > outputs/weekend_20261226/livemath/orchestrator.pid
echo "orchestrator started, PID=$(cat outputs/weekend_20261226/livemath/orchestrator.pid)"
