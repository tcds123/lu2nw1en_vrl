#!/bin/bash
# CS 阶段二: Normal26 普通题收益复验 (156个新求解位置)
# E Normal26×3 = 78, AR2 Normal26×3 = 78, 两臂交错执行
# 新采样记录, 与原始评价分别报告, 不混合
set -e
cd /data/zhuldz/lunwen
source lunwen/bin/activate
source scripts/flash_study/flash_env.sh

EVOLVE_V2=outputs/flash_thinking_study_20261216/evolve_v2
CS_DIR=outputs/flash_thinking_study_20261216/evolver_ar/cs
E_SKILL=outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md
AR2_SKILL=outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md

# Normal26 题号 (逗号分隔, 无空格)
NORMAL_IDS="202602:41,202602:10,202602:16,202512:24,202602:46,202512:21,202602:45,202601:14,202512:36,202601:31,202512:37,202601:24,202601:46,202512:15,202602:15,202602:12,202601:3,202511:4,202512:4,202511:15,202512:26,202601:13,202602:1,202511:18,202512:5,202511:19"

echo "[$(date +%H:%M:%S)] === CS 阶段二: Normal26 收益复验 ==="
echo "E: Normal26×3 = 78 求解位置"
echo "AR2: Normal26×3 = 78 求解位置"
echo "总计: 156 新求解位置"

# E Normal26 (新回执, 独立文件)
echo "[$(date +%H:%M:%S)] 启动 E Normal26×3..."
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm E_normal_recheck --skill "$E_SKILL" \
  --budget 32768 --k 3 --split val --items "$NORMAL_IDS" \
  --thinking on --route flash \
  --out "$CS_DIR/E_normal26_recheck.jsonl" \
  --samples-out "$CS_DIR/E_normal26_recheck.jsonl.samples.jsonl" \
  --trace-dir "$CS_DIR/trace_E_normal_recheck" \
  --workers 12 2>&1 | tee "$CS_DIR/logs/E_normal_recheck.log"

echo "[$(date +%H:%M:%S)] E Normal26 完成"
echo ""

# AR2 Normal26 (新回执, 独立文件)
echo "[$(date +%H:%M:%S)] 启动 AR2 Normal26×3..."
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm AR2_normal_recheck --skill "$AR2_SKILL" \
  --budget 32768 --k 3 --split val --items "$NORMAL_IDS" \
  --thinking on --route flash \
  --out "$CS_DIR/AR2_normal26_recheck.jsonl" \
  --samples-out "$CS_DIR/AR2_normal26_recheck.jsonl.samples.jsonl" \
  --trace-dir "$CS_DIR/trace_AR2_normal_recheck" \
  --workers 12 2>&1 | tee "$CS_DIR/logs/AR2_normal_recheck.log"

echo "[$(date +%H:%M:%S)] AR2 Normal26 完成"
echo ""
echo "[$(date +%H:%M:%S)] === 阶段二复验完成 ==="
