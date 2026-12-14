#!/bin/bash
# #196 Pro SkillOpt 正式 Test 启动 (runner + watchdog 一体)。
# 口径: 显式 --max-tokens 16384 (堵住服务端"长流注入"杠杆) + --stream 1 --thinking-off 1
# (与首轮日志 serialized 一致)。--out-dir 必须显式 (否则 artifact 落入 cwd)。
# runner 自带 resume (todo = items - cache) → 重跑零损失。watchdog 仅在 cache 停涨 >1800s 时重启。
cd /data/zhuldz/lunwen
OUT=outputs/rq3/deepseek-v4-pro
LOG=$OUT/_logs/pro_skillopt_test_resume4.log
CACHE=$OUT/arm_skillopt_test_cache.json
ARGS=(-u scripts/rq3_run_eval_test_s0.py --model deepseek-v4-pro --arm skillopt
  --skill outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/best_skill.md
  --out-dir $OUT --max-tokens 16384 --stream 1 --thinking-off 1 --workers 4)
nohup python3 "${ARGS[@]}" >> $LOG 2>&1 &
RPID=$!
echo "runner pid $RPID log $LOG"
nohup python3 -u scripts/rq3_skillopt_test_watchdog.py $RPID $CACHE 1800 -- python3 "${ARGS[@]}" >> $LOG 2>&1 &
echo "watchdog pid $!"
