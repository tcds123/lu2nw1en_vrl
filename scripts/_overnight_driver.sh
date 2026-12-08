#!/usr/bin/env bash
# 无人值守驱动: 每 20min 跑一次幂等编排, 直到 GLM 全链完成且 Pro net_gate 退出。
set -u
cd /data/zhuldz/lunwen
GLM_DIR=outputs/rq3/glm-5.2-s0-thinkingoff_20261206
EVODIR=outputs/rq3/xmodel_evolver_glm_netgate_20261206
while true; do
  ts=$(date '+%F %T')
  echo "[$ts] driver tick" >> "$GLM_DIR/_driver.log"
  bash scripts/overnight_orchestrate.sh >> "$GLM_DIR/_driver.log" 2>&1
  glm_evo_done=0; [ -d "$EVODIR" ] && ls "$EVODIR"/*/skill_iter*.md >/dev/null 2>&1 && \
    pgrep -f "python[0-9.]* [^ ]*xmodel_evolver_glm_launch.py.*glm-5.2-s0-thinkingoff" >/dev/null || true
  # 终止条件: GLM evolver 已启动且当前无 GLM 任何阶段在跑 + Pro 已退出
  glm_any=$(pgrep -f "python[0-9.]* [^ ]*(rq3_a_s0_train.py.*glm-5.2-s0-thinkingoff|rq3_b_eval_val.py.*glm-5.2-s0-thinkingoff|xmodel_skillopt_launch.py --model glm-5.2|xmodel_evolver_glm_launch.py.*glm-5.2-s0-thinkingoff)" | wc -l)
  pro_alive=$(kill -0 93890 2>/dev/null && echo Y || echo N)
  echo "[$ts] driver: glm_any=$glm_any pro_alive=$pro_alive skillopt_launched=$([ -f $GLM_DIR/_skillopt_launched ]&&echo Y||echo N) evolver_launched=$([ -f $GLM_DIR/_evolver_launched ]&&echo Y||echo N)" >> "$GLM_DIR/_driver.log"
  # 全部完成: evolver 已启动过 且 当前无 GLM 进程 且 Pro 退出
  if [ -f "$GLM_DIR/_evolver_launched" ] && [ "$glm_any" -eq 0 ] && [ "$pro_alive" = "N" ]; then
    echo "[$ts] ALL DONE — driver exit" >> "$GLM_DIR/_driver.log"; break
  fi
  sleep 1200
done
