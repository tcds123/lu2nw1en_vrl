#!/bin/bash
# RQ3-D (D1') 启动包装: key 从 configs/models_aimp.local.yaml 读入环境变量, 不打印。
# 用法: bash scripts/rq3_d_run.sh --ids @outputs/rq3/deepseek-v4-pro/d1p/batch20.ids
set -uo pipefail
ROOT=/data/zhuldz/lunwen; cd "$ROOT"
KEY=$(python3 -c "
import yaml
p=yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v4-pro']
print(p['api_key'])")
export QWEN_CHAT_API_KEY="$KEY"; unset KEY
exec python3 -u scripts/rq3_d_regress_attribution.py "$@"
