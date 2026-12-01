#!/bin/bash
# RQ3-A 基础设施失败补跑包装 (不打印 key)
# 用法: bash scripts/rq3_a_refill.sh <model> <train|val> <ids 逗号分隔或 @文件>
# 与 rq3_b_train_arm1.py 同源: key/base_url 从 configs/models_aimp.local.yaml 读入环境变量。
set -euo pipefail
ROOT=/data/zhuldz/lunwen
MODEL=$1; STAGE=$2; IDS=$3
cd "$ROOT"

IDS=$(echo "$IDS" | sed 's/^@//')
if [ -f "$IDS" ]; then IDS=$(cat "$IDS"); fi

export RQ3_MODEL=$MODEL
KEY=$(python3 -c "
import yaml,sys
p=yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']
print(p['api_key'])
print(p['base_url'])" | sed -n 1p)
BASE=$(python3 -c "
import yaml
p=yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']
print(p['base_url'])")
export QWEN_CHAT_API_KEY="$KEY"
unset KEY
# 2026-11-30 #27: 单次 HTTP 300s × 5 重试 > 600s 外框 → 旧行为是全部压在 socket 上,
# 600s 外框只能 SIGTERM 一次。补跑时收紧到 240s/次, 让重试在窗口内真正发生一次。
export QWEN_CHAT_TIMEOUT_SECONDS="${QWEN_CHAT_TIMEOUT_SECONDS:-240}"

if [ "$STAGE" = "train" ]; then
  exec python3 -u scripts/rq3_a_s0_train.py --model "$MODEL" --out-dir "outputs/rq3/$MODEL" \
    --base-url "$BASE" --rpm 12 --burst 2 --workers 2 --only-ids "$IDS"
else
  exec python3 -u scripts/rq3_b_eval_val.py --model "$MODEL" --out-dir "outputs/rq3/$MODEL" --base-url "$BASE" --rpm 12 --burst 2 --workers 2 --only-ids "$IDS"
fi
