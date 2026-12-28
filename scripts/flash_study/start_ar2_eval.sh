#!/bin/bash
cd /data/zhuldz/lunwen
source lunwen/bin/activate
source scripts/flash_study/flash_env.sh
nohup python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm AR2 \
  --skill outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md \
  --budget 32768 --k 3 --split val --thinking on --route flash \
  --out outputs/flash_thinking_study_20261216/evolve_v2/AR2_val53_32768.jsonl \
  --samples-out outputs/flash_thinking_study_20261216/evolve_v2/AR2_val53_32768.jsonl.samples.jsonl \
  --trace-dir outputs/flash_thinking_study_20261216/evolve_v2/trace_AR2_val53 \
  --workers 12 \
  > outputs/flash_thinking_study_20261216/evolve_v2/AR2_val53_eval.log 2>&1 &
echo $! > outputs/flash_thinking_study_20261216/evolve_v2/AR2_eval.pid
echo "AR2 eval started, PID=$(cat outputs/flash_thinking_study_20261216/evolve_v2/AR2_eval.pid)"
