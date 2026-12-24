#!/usr/bin/env bash
# 自动衔接: 检测 Phase B (ON) 全部 9 配置满 106 后, 自动启动 Thinking OFF 六臂评估.
# 不重启/不打断当前编排器 (PID 69833 旧状态机 A→B→D→C→E 无 B2 分支).
# 设计: 轮询 9 个 jsonl 行数, 全部 >=106 且无运行中的 unified_eval 进程时 → 启动 OFF.
# 防重入: 启动后写 .off_launched 标记, 已启动则退出.
# Usage: bash scripts/flash_study/auto_link_off_eval.sh
# 建议后台运行: nohup bash scripts/flash_study/auto_link_off_eval.sh > outputs/flash_thinking_study_20261216/auto_link_off.log 2>&1 &
set -uo pipefail
cd /data/zhuldz/lunwen

UE=outputs/flash_thinking_study_20261216/unified_eval
MARKER=outputs/flash_thinking_study_20261216/.off_launched
POLL_INTERVAL=120  # 2 分钟轮询一次

log() { echo "[$(date '+%m-%d %H:%M:%S')] [auto-link] $*"; }

# 防重入
if [ -f "$MARKER" ]; then
  log "OFF 评估已启动过 (标记 $MARKER 存在), 退出"
  exit 0
fi

log "启动自动衔接监控: 等待 Phase B (ON) 9 配置全部满 106"

while true; do
  # 1. 检查 9 配置是否全部满 106
  all_done=true
  for f in S0_16384 S0_32768 S0_65536 SkillOpt_16384 SkillOpt_32768 SkillOpt_65536 Evolver_16384 Evolver_32768 Evolver_65536; do
    n=$(wc -l < "$UE/$f.jsonl" 2>/dev/null || echo 0)
    if [ "$n" -lt 106 ]; then
      all_done=false
      break
    fi
  done

  if [ "$all_done" = "false" ]; then
    # 报告进度
    done_count=0
    for f in S0_16384 S0_32768 S0_65536 SkillOpt_16384 SkillOpt_32768 SkillOpt_65536 Evolver_16384 Evolver_32768 Evolver_65536; do
      n=$(wc -l < "$UE/$f.jsonl" 2>/dev/null || echo 0)
      [ "$n" -ge 106 ] && done_count=$((done_count+1))
    done
    log "Phase B 进度: $done_count/9 配置满 106, 继续等待 (轮询 ${POLL_INTERVAL}s)"
    sleep "$POLL_INTERVAL"
    continue
  fi

  # 2. 全部满 106 — 确认无运行中的 unified_eval 进程 (避免与 Phase B 收尾/Phase D 抢资源)
  running=$(pgrep -f "unified_eval_3arm.py" | head -1)
  if [ -n "$running" ]; then
    log "9 配置已满 106, 但仍有 unified_eval 进程运行 (PID $running, 可能 Phase D 诊断), 等待其结束"
    sleep "$POLL_INTERVAL"
    continue
  fi

  # 3. 条件满足 — 启动 OFF 六臂评估
  log "★★★ Phase B (ON) 9 配置全部完成且无运行中评估进程 → 启动 Thinking OFF 六臂评估"
  log "★ 开关已验收 (thinking:{type:disabled} 真关闭原生推理, reason_chars=0)"
  log "★ 固定 32K, test106, k=3, 复用冻结三 Skill (不重新训练)"

  # 写防重入标记
  date > "$MARKER"

  # 启动 OFF 评估 (前台运行, 日志同步落盘)
  bash scripts/flash_study/launch_unified_eval_off.sh 2>&1 | tee -a outputs/flash_thinking_study_20261216/phase_b2_off.log

  log "★★★ Thinking OFF 六臂评估完成"
  log "★ 下一步: 运行交互效应分析 python3 scripts/flash_study/interaction_analysis.py"

  # 4. OFF 完成后自动跑交互效应分析
  if [ -f "outputs/flash_thinking_study_20261216/unified_eval_off/S0_32768.jsonl" ] && \
     [ -f "outputs/flash_thinking_study_20261216/unified_eval_off/Evolver_32768.jsonl" ]; then
    log "★ OFF 数据齐, 自动运行交互效应分析"
    python3 -u scripts/flash_study/interaction_analysis.py 2>&1 | tee -a outputs/flash_thinking_study_20261216/interaction_analysis.log
    log "★ 交互效应分析完成 → outputs/flash_thinking_study_20261216/audit/interaction_report.json"
  fi

  log "自动衔接全部完成, 退出"
  exit 0
done
