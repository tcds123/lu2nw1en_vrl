#!/bin/bash
# CS 阶段二完成处理器: 等Normal26复验完成 → 分析 → 按预锁决策推进
cd /data/zhuldz/lunwen
source lunwen/bin/activate

CS_DIR=outputs/flash_thinking_study_20261216/evolver_ar/cs
E_J="$CS_DIR/E_normal26_recheck.jsonl"
A_J="$CS_DIR/AR2_normal26_recheck.jsonl"
W=outputs/weekend_20261226/livemath

echo "[CS-handler] 等待阶段二 Normal26 复验完成 (E+AR2各26行)..."
while true; do
  en=$(wc -l < "$E_J" 2>/dev/null | tr -d '[:space:]' || echo 0)
  an=$(wc -l < "$A_J" 2>/dev/null | tr -d '[:space:]' || echo 0)
  [ -z "$en" ] && en=0
  [ -z "$an" ] && an=0
  if [ "$en" -ge 26 ] 2>/dev/null && [ "$an" -ge 26 ] 2>/dev/null; then
    echo "[CS-handler] 阶段二完成: E=$en AR2=$an"
    break
  fi
  if ! ps -p 14157 > /dev/null 2>&1; then
    echo "[CS-handler] 阶段二进程退出 E=$en AR2=$an"
    break
  fi
  sleep 90
done
sleep 5

# 1. 阶段二分析
echo "[CS-handler] 运行阶段二收益稳定性分析..."
python3 -I scripts/flash_study/cs_stage2_analysis.py 2>&1 | tee "$CS_DIR/logs/stage2_analysis.log"

# 1b. S0 Normal26 补测 (区分能力获得vs能力恢复, 最多78次)
S0_SKILL="/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
if [ ! -f "$CS_DIR/S0_normal26_recheck.jsonl" ] || [ "$(grep -c . "$CS_DIR/S0_normal26_recheck.jsonl" 2>/dev/null)" -lt 26 ]; then
  echo "[CS-handler] 补测 S0 Normal26×3 (区分能力获得vs恢复)..."
  source scripts/flash_study/flash_env.sh
  NORMAL_IDS="202602:41,202602:10,202602:16,202512:24,202602:46,202512:21,202602:45,202601:14,202512:36,202601:31,202512:37,202601:24,202601:46,202512:15,202602:15,202602:12,202601:3,202511:4,202512:4,202511:15,202512:26,202601:13,202602:1,202511:18,202512:5,202511:19"
  python3 -I scripts/flash_study/unified_eval_3arm.py \
    --arm S0_normal_recheck --skill "$S0_SKILL" \
    --budget 32768 --k 3 --split val --items "$NORMAL_IDS" \
    --thinking on --route flash \
    --out "$CS_DIR/S0_normal26_recheck.jsonl" \
    --samples-out "$CS_DIR/S0_normal26_recheck.jsonl.samples.jsonl" \
    --trace-dir "$CS_DIR/trace_S0_normal_recheck" \
    --workers 12 2>&1 | tee "$CS_DIR/logs/S0_normal_recheck.log"
  echo "[CS-handler] S0 Normal26 补测完成"
  # 能力获得vs恢复分析
  python3 -I scripts/flash_study/cs_s0_analysis.py 2>&1 | tee "$CS_DIR/logs/cs_s0_analysis.log"
fi

# 2. 读决策
DECISION=$(python3 -I -c "import json;d=json.load(open('$CS_DIR/reports/stage2_stability.json'));print(d['decision'])")
echo "[CS-handler] 决策: $DECISION"

if [ "$DECISION" = "CONTINUE" ]; then
  echo "[CS-handler] ✓ 进入阶段三: CS-Auto 适用条件生成..."
  # 阶段三: 先补 AR2 Train18 (E已有诊断轨迹)
  # AR2 Train18 评价 (最多54次)
  echo "[CS-handler] 补充 AR2 Train18×3..."
  TRAIN_IDS="202511:14,202511:16,202511:20,202511:26,202511:3,202512:14,202512:8,202601:22,202601:23,202601:33,202601:41,202601:44,202602:2,202602:22,202602:27,202602:30,202602:31,202602:7"
  source scripts/flash_study/flash_env.sh
  python3 -I scripts/flash_study/unified_eval_3arm.py \
    --arm AR2_train18 --skill outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md \
    --budget 32768 --k 3 --split train --items "$TRAIN_IDS" \
    --thinking on --route flash \
    --out "$CS_DIR/AR2_train18.jsonl" \
    --samples-out "$CS_DIR/AR2_train18.jsonl.samples.jsonl" \
    --trace-dir "$CS_DIR/trace_AR2_train18" \
    --workers 12 2>&1 | tee "$CS_DIR/logs/AR2_train18.log"

  # CS-Auto 生成
  echo "[CS-handler] 生成 CS-Auto 适用条件..."
  python3 -I scripts/flash_study/cs_auto_generate.py 2>&1 | tee "$CS_DIR/logs/cs_auto_generate.log"

  # 阶段四: Meta27 补充评价
  echo "[CS-handler] 阶段四: Meta27 补充评价..."
  META_IDS=$(python3 -I -c "
import sys;sys.path.insert(0,'rl/train/verl1/skill_evolution/runf_lib');sys.path.insert(0,'/data/zhuldz/skillopt')
from tf_global_v2_math import load_split, meta_qid_set
SPLIT='/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
val=load_split(SPLIT,'val',shuffle_seed=0);vm=meta_qid_set(val)
print(','.join(sorted(str(it['id']) for it in val if str(it['id']) in vm)))
")
  # E Meta27
  python3 -I scripts/flash_study/unified_eval_3arm.py \
    --arm E_meta_recheck --skill outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md \
    --budget 32768 --k 3 --split val --items "$META_IDS" \
    --thinking on --route flash \
    --out "$CS_DIR/E_meta27_recheck.jsonl" \
    --samples-out "$CS_DIR/E_meta27_recheck.jsonl.samples.jsonl" \
    --trace-dir "$CS_DIR/trace_E_meta_recheck" \
    --workers 12 2>&1 | tee "$CS_DIR/logs/E_meta_recheck.log"
  # AR2 Meta27
  python3 -I scripts/flash_study/unified_eval_3arm.py \
    --arm AR2_meta_recheck --skill outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md \
    --budget 32768 --k 3 --split val --items "$META_IDS" \
    --thinking on --route flash \
    --out "$CS_DIR/AR2_meta27_recheck.jsonl" \
    --samples-out "$CS_DIR/AR2_meta27_recheck.jsonl.samples.jsonl" \
    --trace-dir "$CS_DIR/trace_AR2_meta_recheck" \
    --workers 12 2>&1 | tee "$CS_DIR/logs/AR2_meta_recheck.log"

  # 阶段四: 五组对照
  echo "[CS-handler] 阶段四: 五组方法完整对照..."
  python3 -I scripts/flash_study/cs_stage4_eval.py 2>&1 | tee "$CS_DIR/logs/stage4_eval.log"

elif [ "$DECISION" = "WEAK_POSITIVE_STOP" ]; then
  echo "[CS-handler] △ 弱正向信号, 保留分析结果后停止"
elif [ "$DECISION" = "STOP" ]; then
  echo "[CS-handler] ✗ 停止CS候选开发, 保留父本"
fi

echo "[CS-handler] 阶段二处理完成"
echo "{\"ts\":\"$(date +%Y-%m-%d\ %H:%M:%S)\",\"type\":\"cs_stage2_handler_done\",\"detail\":\"decision=$DECISION\"}" >> $W/events.jsonl
