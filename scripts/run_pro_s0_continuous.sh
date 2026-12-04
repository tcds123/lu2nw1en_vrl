#!/usr/bin/env bash
# Pro S₀ 连续推进 → 全量 Val394 (2026-12-03 策略: 软预算+断路器自适应+断点续跑; train/val 共享账本 --share-budget)。
# train 现状: 785 全 agent_ok (1348 经 #169 oracle 修复离线重判为真实失败; 其余 8 道为端点 500/断连/超时,
# 已 inner 5retry×5 次真实失败 → 记 infra/undeterminable, 0 有效返回, 不再盲目重试, 优先完成 Val 与后续)。
set -u
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true
LOG=outputs/rq3/logs
mkdir -p "$LOG"
TS_LOG="$LOG/pro_s0_val_20261203.log"
COMMON="--model deepseek-v4-pro --max-tokens 16384 --timeout 300 --workers 14 --rpm 24 --budget-cap 1296"
echo "[wrap $(date +%H:%M:%S)] Val394 起跑 (--share-budget 续记 train 账本)" >> "$TS_LOG"
python scripts/p0_xmodel_s0_runner_v2.py --run --split val --share-budget $COMMON >> "$TS_LOG" 2>&1
RC=$?
echo "[wrap $(date +%H:%M:%S)] Val394 exit=$RC" >> "$TS_LOG"
