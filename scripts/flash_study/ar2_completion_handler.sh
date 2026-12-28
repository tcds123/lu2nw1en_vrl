#!/bin/bash
# AR2 完成处理器 — 等 AR2 Val53 达53行后自动推进完整性校验+StageD+决策
# 单进程, 避免竞态
cd /data/zhuldz/lunwen
source lunwen/bin/activate

J=outputs/flash_thinking_study_20261216/evolve_v2/AR2_val53_32768.jsonl
W=outputs/weekend_20261226/livemath
EVOLVE_V2=outputs/flash_thinking_study_20261216/evolve_v2
EVOLVER_AR=outputs/flash_thinking_study_20261216/evolver_ar
PARENT=outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md

echo "[AR2-handler] 等待 AR2 Val53 完成 (53行)..."
while true; do
  n=$(grep -c . "$J" 2>/dev/null || echo 0)
  if [ "$n" -ge 53 ]; then
    echo "[AR2-handler] AR2 完成: $n 行"
    break
  fi
  # 检查进程是否还在
  if ! ps -p 24922 > /dev/null 2>&1; then
    echo "[AR2-handler] AR2 求解器退出, 当前行数=$n/53"
    if [ "$n" -lt 53 ]; then
      echo "[AR2-handler] ⚠ 未完成, 需人工介入"
    fi
    break
  fi
  sleep 60
done

# 等5秒让文件写完
sleep 5

# 验证行数
n=$(grep -c . "$J" 2>/dev/null || echo 0)
echo "[AR2-handler] 最终行数: $n"

if [ "$n" -lt 53 ]; then
  echo "[AR2-handler] AR2 未完成, 退出"
  echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_handler_incomplete","detail":"行数'$n'/53"}' >> $W/events.jsonl
  exit 1
fi

# 1. 完整性校验
echo "[AR2-handler] 运行完整性校验..."
python3 -I scripts/flash_study/evolver_ar_integrity_check.py \
  "$EVOLVE_V2/AR2_val53_32768.jsonl" \
  "$EVOLVE_V2/EvolverParent_val53_32768.jsonl" \
  "$EVOLVER_AR/candidate_AR2.md" \
  "$PARENT"
RC=$?
echo "[AR2-handler] 完整性校验 rc=$RC"

if [ $RC -ne 0 ]; then
  echo "[AR2-handler] ⚠ 完整性校验失败, 不进入Stage D"
  echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_integrity_failed","detail":"校验未通过"}' >> $W/events.jsonl
  exit 1
fi

# 2. Stage D (AR2 vs 父本)
echo "[AR2-handler] 运行 Stage D..."
python3 -I scripts/flash_study/evolver_ar_stageD_eval.py
echo '[AR2-handler] Stage D 完成'

# 3. 读 Stage D 报告判断晋升
REPORT="$EVOLVE_V2/evolver_ar_stageD_report.json"
if [ -f "$REPORT" ]; then
  AR2_NP=$(python3 -I -c "import json;d=json.load(open('$REPORT'));a=d.get('candidates',{}).get('AR2',{});print(a.get('overall',{}).get('n_pass',0))" 2>/dev/null || echo 0)
  echo "[AR2-handler] AR2 n_pass=$AR2_NP/159 (父本75)"
  echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_stageD_done","detail":"AR2 n_pass='$AR2_NP'/159"}' >> $W/events.jsonl

  if [ "$AR2_NP" -gt 75 ]; then
    echo "[AR2-handler] ✓ AR2 晋升! 启动 Test106×3..."
    echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_promoted","detail":"'$AR2_NP'>75, 启动Test106"}' >> $W/events.jsonl
    # Test106 终评
    nohup python3 -I scripts/flash_study/unified_eval_3arm.py \
      --arm AR2 --skill "$EVOLVER_AR/candidate_AR2.md" \
      --budget 32768 --k 3 --split test --thinking on --route flash \
      --out "$EVOLVE_V2/AR2_test106_32768.jsonl" \
      --samples-out "$EVOLVE_V2/AR2_test106_32768.jsonl.samples.jsonl" \
      --trace-dir "$EVOLVE_V2/trace_AR2_test106" \
      --workers 12 --append \
      > "$EVOLVE_V2/AR2_test106_eval.log" 2>&1 &
    echo "[AR2-handler] Test106 PID=$!"
    # 冻结
    python3 -I -c "
import json,hashlib,os
W='$W'
ar2='$EVOLVER_AR/candidate_AR2.md'
sha=hashlib.sha256(open(ar2,'rb').read()).hexdigest()[:8]
freeze={'arm':'AR2','cand_path':ar2,'sha256_8':sha,'val_n_pass':$AR2_NP,'parent_n_pass':75,'promoted':True,'frozen_at':'$(date +%Y-%m-%d\ %H:%M:%S)'}
json.dump(freeze,open(f'{W}/freeze/AR2_freeze.json','w'),ensure_ascii=False,indent=2)
print('已冻结AR2')
"
    # Append 消融 (任务书: 晋升才做)
    echo "[AR2-handler] 启动 Append 消融..."
    python3 -I scripts/flash_study/evolver_ar_append_ablation.py
    nohup python3 -I scripts/flash_study/unified_eval_3arm.py \
      --arm Append --skill "$EVOLVER_AR/candidate_Append.md" \
      --budget 32768 --k 3 --split val --thinking on --route flash \
      --out "$EVOLVE_V2/Append_val53_32768.jsonl" \
      --samples-out "$EVOLVE_V2/Append_val53_32768.jsonl.samples.jsonl" \
      --trace-dir "$EVOLVE_V2/trace_Append_val53" \
      --workers 12 --append \
      > "$EVOLVE_V2/Append_val53_eval.log" 2>&1 &
    echo "[AR2-handler] Append Val53 PID=$!"
  else
    echo "[AR2-handler] AR2 未晋升 ($AR2_NP <= 75), 保留父本, 停止搜索"
    echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_not_promoted","detail":"'$AR2_NP'<=75, 保留父本, 停止搜索"}' >> $W/events.jsonl
  fi
fi

# 4. 离线统计 + 报告
echo "[AR2-handler] 运行离线统计..."
python3 -I scripts/flash_study/weekend_offline_stats.py
echo "[AR2-handler] 生成最终报告..."
python3 -I scripts/flash_study/weekend_final_report.py
echo '[AR2-handler] 全部完成'
echo '{"ts":"'$(date +%Y-%m-%d\ %H:%M:%S)'","type":"AR2_handler_done","detail":"AR2完成处理+统计+报告"}' >> $W/events.jsonl
