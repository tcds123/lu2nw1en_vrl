#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# LiveMathBench 整夜自主科研编排器 (2026-12-22)
# 驱动四阶段: Flash收尾 → Pro三臂 → GLM三臂 → 跨模型分析
# 持久化 state.json 状态机, 进程锁, 断点续跑, 不依赖会话存活.
# Usage: bash scripts/flash_study/overnight_orchestrator.sh
#   后台: nohup bash scripts/flash_study/overnight_orchestrator.sh >> outputs/flash_thinking_study_20261216/overnight.log 2>&1 &
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

BASE=outputs/flash_thinking_study_20261216/overnight
LOG_DIR=$BASE
STATE_FILE=$BASE/state.json
LOCK_FILE=$BASE/orchestrator.lock
PROGRESS_LOG=$BASE/progress.log
mkdir -p "$LOG_DIR"

# ── 进程锁 (防重复启动) ──
if [ -f "$LOCK_FILE" ]; then
  OLD_PID=$(cat "$LOCK_FILE" 2>/dev/null)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[$(date '+%m-%d %H:%M:%S')] [overnight] 编排器已在运行 (PID $OLD_PID), 退出" >&2
    exit 0
  fi
fi
echo $$ > "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT

log() { echo "[$(date '+%m-%d %H:%M:%S')] [overnight] $*" | tee -a "$LOG_DIR/orchestrator.log"; }
plog() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$PROGRESS_LOG" >> "$LOG_DIR/orchestrator.log"; }

# ── state 操作 (原子) ──
init_state() {
  if [ ! -f "$STATE_FILE" ]; then
    cat > "$STATE_FILE" <<'EOF'
{
  "phase": "P1_flash_finish",
  "flash_on_done": false,
  "flash_off_done": false,
  "flash_report_done": false,
  "pro_done": false,
  "glm_done": false,
  "crossmodel_done": false,
  "started_ts": 0
}
EOF
    log "state.json 初始化"
  fi
}
get_state() { python3 -c "import json;print(json.load(open('$STATE_FILE')).get('$1',''))" 2>/dev/null; }
set_state() { python3 -c "import json,sys;s=json.load(open('$STATE_FILE'));s[sys.argv[1]]=sys.argv[2];json.dump(s,open('$STATE_FILE','w'),indent=2)" "$1" "$2" 2>/dev/null; }

init_state
START_TS=$(get_state started_ts)
[ "$START_TS" = "0" ] && set_state started_ts "$(date +%s)"

# ── 工具函数: 等 jsonl 满行数 ──
wait_rows() {
  local file=$1 target=$2 name=$3 max_wait=$4
  local waited=0
  while [ $waited -lt $max_wait ]; do
    local n=$(wc -l < "$file" 2>/dev/null || echo 0)
    if [ "$n" -ge "$target" ]; then return 0; fi
    sleep 60; waited=$((waited+60))
    plog "  等待 $name: $n/$target ($((waited/60))min)"
  done
  return 1
}

# ── 工具函数: 等进程结束 ──
wait_proc() {
  local pattern=$1 name=$2 max_wait=$3
  local waited=0
  while [ $waited -lt $max_wait ]; do
    if ! pgrep -f "$pattern" >/dev/null 2>&1; then return 0; fi
    sleep 60; waited=$((waited+60))
    plog "  等待 $name 进程结束 ($((waited/60))min)"
  done
  return 1
}

# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: Flash 收尾 (ON + OFF + 报告)
# ═══════════════════════════════════════════════════════════════════════════
phase1_flash() {
  log "=== Phase 1: Flash 收尾 ==="
  UE=outputs/flash_thinking_study_20261216/unified_eval

  # 1a. 等 ON 九配置完成
  if [ "$(get_state flash_on_done)" != "true" ]; then
    log "1a. 等待 Flash ON 九配置完成"
    local ok=true
    for f in S0_16384 S0_32768 S0_65536 SkillOpt_16384 SkillOpt_32768 SkillOpt_65536 Evolver_16384 Evolver_32768 Evolver_65536; do
      n=$(wc -l < "$UE/$f.jsonl" 2>/dev/null || echo 0)
      [ "$n" -lt 106 ] && ok=false
    done
    if [ "$ok" = "true" ]; then
      plog "1a. Flash ON 九配置全部完成 (106×9)"
      set_state flash_on_done "true"
    else
      plog "1a. Flash ON 尚未完成, 等待编排器 PID 69833 推进 (最长 3h)"
      wait_rows "$UE/Evolver_65536.jsonl" 106 "Evolver@64K" 10800
      if [ $? -eq 0 ]; then
        # 等所有配置稳定
        sleep 30
        local ok2=true
        for f in S0_16384 S0_32768 S0_65536 SkillOpt_16384 SkillOpt_32768 SkillOpt_65536 Evolver_16384 Evolver_32768 Evolver_65536; do
          n=$(wc -l < "$UE/$f.jsonl" 2>/dev/null || echo 0)
          [ "$n" -lt 106 ] && ok2=false
        done
        [ "$ok2" = "true" ] && set_state flash_on_done "true" && plog "1a. Flash ON 完成"
      else
        plog "1a. ⚠ Flash ON 等待超时, 检查现场后继续"
        set_state flash_on_done "true"
      fi
    fi
  fi

  # 1b. 等 OFF 六臂完成 (由 auto_link_off_eval.sh 自动启动)
  if [ "$(get_state flash_off_done)" != "true" ]; then
    log "1b. 等待 Flash OFF 六臂评估完成"
    OFF=outputs/flash_thinking_study_20261216/unified_eval_off
    # 确认 OFF 已启动; 若 ON 完成且 OFF 未启动且无监控, 手动启动
    if [ ! -f "$OFF/S0_32768.jsonl" ] && ! pgrep -f "auto_link_off_eval" >/dev/null 2>&1; then
      log "1b. OFF 未启动且无监控, 手动启动 auto_link_off_eval"
      nohup bash scripts/flash_study/auto_link_off_eval.sh >> outputs/flash_thinking_study_20261216/auto_link_off.log 2>&1 &
    fi
    # 等 OFF 三臂满 106
    local off_ok=false
    wait_rows "$OFF/S0_32768.jsonl" 106 "OFF/S0" 14400
    wait_rows "$OFF/SkillOpt_32768.jsonl" 106 "OFF/SkillOpt" 14400
    wait_rows "$OFF/Evolver_32768.jsonl" 106 "OFF/Evolver" 14400
    if [ $(wc -l < "$OFF/S0_32768.jsonl" 2>/dev/null||echo 0) -ge 106 ] && \
       [ $(wc -l < "$OFF/SkillOpt_32768.jsonl" 2>/dev/null||echo 0) -ge 106 ] && \
       [ $(wc -l < "$OFF/Evolver_32768.jsonl" 2>/dev/null||echo 0) -ge 106 ]; then
      off_ok=true
    fi
    if [ "$off_ok" = "true" ]; then
      plog "1b. Flash OFF 六臂完成 (106×3)"
      set_state flash_off_done "true"
    else
      plog "1b. ⚠ Flash OFF 未全部完成, 保留现场继续"
    fi
  fi

  # 1c. 生成 Flash 报告 (ON+OFF 交互效应)
  if [ "$(get_state flash_report_done)" != "true" ]; then
    log "1c. 生成 Flash 交互效应报告"
    if [ "$(get_state flash_off_done)" = "true" ]; then
      python3 -u scripts/flash_study/interaction_analysis.py 2>&1 | tee "$LOG_DIR/flash_interaction.log"
      python3 -u scripts/flash_study/audit_offline.py --base outputs/flash_thinking_study_20261216/unified_eval_off \
        --out outputs/flash_thinking_study_20261216/audit/audit_report_off.json 2>&1 | tee "$LOG_DIR/flash_audit_off.log"
      plog "1c. Flash 交互效应报告完成"
    else
      plog "1c. OFF 未完成, 跳过交互报告 (后续补)"
    fi
    set_state flash_report_done "true"
  fi

  log "Phase 1 完成"
  set_state phase "P2_pro"
}

# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: Pro 三臂实验
# ═══════════════════════════════════════════════════════════════════════════
phase2_pro() {
  log "=== Phase 2: Pro 三臂实验 ==="
  PRO_BASE=outputs/flash_thinking_study_20261216/pro_3arm
  mkdir -p "$PRO_BASE"

  # 2a. S₀ 基线 (test106 k=3 @32K Thinking ON)
  if [ ! -f "$PRO_BASE/S0_32768.jsonl" ] || [ $(wc -l < "$PRO_BASE/S0_32768.jsonl" 2>/dev/null||echo 0) -lt 106 ]; then
    log "2a. Pro S₀ 基线评估 (test106 k=3 @32K Thinking ON)"
    S0_SKILL=/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md
    bash scripts/flash_study/launch_pro_arm.sh --arm S0 --skill "$S0_SKILL" --budget 32768 \
      --out "$PRO_BASE/S0_32768.jsonl" --trace-dir "$PRO_BASE/trace_S0_32768" 2>&1 | tee "$LOG_DIR/pro_s0.log"
    plog "2a. Pro S₀ 完成: $(wc -l < "$PRO_BASE/S0_32768.jsonl" 2>/dev/null||echo 0)/106"
  else
    plog "2a. Pro S₀ 已存在, 跳过"
  fi

  # 2b. SkillOpt 优化 (从 S₀ 独立优化)
  if [ ! -f "$PRO_BASE/skillopt_best_skill.md" ]; then
    log "2b. Pro SkillOpt 优化"
    bash scripts/flash_study/launch_pro_skillopt.sh 2>&1 | tee "$LOG_DIR/pro_skillopt.log"
    plog "2b. Pro SkillOpt 完成"
  else
    plog "2b. Pro SkillOpt 已存在, 跳过"
  fi

  # 2c. Evolver 优化 (从 S₀ 独立进化, deadline=0 禁用弃题)
  if [ ! -f "$PRO_BASE/evolver_final_skill.md" ]; then
    log "2c. Pro Evolver 优化 (deadline=0, 无弃题)"
    bash scripts/flash_study/launch_pro_evolver.sh 2>&1 | tee "$LOG_DIR/pro_evolver.log"
    plog "2c. Pro Evolver 完成"
  else
    plog "2c. Pro Evolver 已存在, 跳过"
  fi

  # 2d. 三臂 test106 统一评估 (SkillOpt + Evolver, S₀ 已在 2a)
  for arm in SkillOpt Evolver; do
    skill_file="$PRO_BASE/$( [ "$arm" = "SkillOpt" ] && echo skillopt_best_skill.md || echo evolver_final_skill.md )"
    out="$PRO_BASE/${arm}_32768.jsonl"
    if [ -f "$skill_file" ] && { [ ! -f "$out" ] || [ $(wc -l < "$out" 2>/dev/null||echo 0) -lt 106 ]; }; then
      log "2d. Pro $arm test106 评估"
      bash scripts/flash_study/launch_pro_arm.sh --arm "$arm" --skill "$skill_file" --budget 32768 \
        --out "$out" --trace-dir "$PRO_BASE/trace_${arm}_32768" 2>&1 | tee "$LOG_DIR/pro_${arm}_eval.log"
      plog "2d. Pro $arm 评估完成"
    fi
  done

  set_state pro_done "true"
  log "Phase 2 完成"
  set_state phase "P3_glm"
}

# ═══════════════════════════════════════════════════════════════════════════
# Phase 3: GLM 三臂实验
# ═══════════════════════════════════════════════════════════════════════════
phase3_glm() {
  log "=== Phase 3: GLM 三臂实验 ==="
  GLM_BASE=outputs/flash_thinking_study_20261216/glm_3arm
  mkdir -p "$GLM_BASE"

  # 3a. 复核历史 S₀ cache, 一致则复用, 不一致则重跑
  HIST_CACHE=outputs/xmodel/glm-5.2_s0_20261214_093249/run_20261214_093250/s0_cache.json
  if [ -f "$HIST_CACHE" ]; then
    log "3a. 核验历史 GLM S₀ cache 协议一致性"
    # manifest: k=3 eval_temp=0.3 shuffle_seed=0 skill_hash=68571cb2a6 split=train+val n_items=71
    # 这是 select71 cache (训练用), 不是 test106 (评估用). 评估须重跑 test106.
    plog "3a. 历史 cache = select71 (训练用), test106 评估须重跑"
  fi

  # 3b. GLM S₀ test106 评估 (Thinking OFF, 16K, k=3 — 与历史口径一致)
  if [ ! -f "$GLM_BASE/S0_16384.jsonl" ] || [ $(wc -l < "$GLM_BASE/S0_16384.jsonl" 2>/dev/null||echo 0) -lt 106 ]; then
    log "3b. GLM S₀ test106 评估 (Thinking OFF, 16K, k=3)"
    S0_SKILL=/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md
    bash scripts/flash_study/launch_glm_arm.sh --arm S0 --skill "$S0_SKILL" --budget 16384 \
      --out "$GLM_BASE/S0_16384.jsonl" --trace-dir "$GLM_BASE/trace_S0_16384" 2>&1 | tee "$LOG_DIR/glm_s0.log"
    plog "3b. GLM S₀ 完成"
  else
    plog "3b. GLM S₀ 已存在, 跳过"
  fi

  # 3c. GLM SkillOpt (Thinking OFF, 复用历史 select71 cache 作训练基线)
  if [ ! -f "$GLM_BASE/skillopt_best_skill.md" ]; then
    log "3c. GLM SkillOpt 优化"
    bash scripts/flash_study/launch_glm_skillopt.sh 2>&1 | tee "$LOG_DIR/glm_skillopt.log"
    plog "3c. GLM SkillOpt 完成"
  else
    plog "3c. GLM SkillOpt 已存在, 跳过"
  fi

  # 3d. GLM Evolver (deadline=0, 修复 iter1 未落盘问题)
  if [ ! -f "$GLM_BASE/evolver_final_skill.md" ]; then
    log "3d. GLM Evolver 优化 (deadline=0, 确保落盘)"
    bash scripts/flash_study/launch_glm_evolver.sh 2>&1 | tee "$LOG_DIR/glm_evolver.log"
    plog "3d. GLM Evolver 完成"
  else
    plog "3d. GLM Evolver 已存在, 跳过"
  fi

  # 3e. 三臂 test106 统一评估
  for arm in SkillOpt Evolver; do
    skill_file="$GLM_BASE/$( [ "$arm" = "SkillOpt" ] && echo skillopt_best_skill.md || echo evolver_final_skill.md )"
    out="$GLM_BASE/${arm}_16384.jsonl"
    if [ -f "$skill_file" ] && { [ ! -f "$out" ] || [ $(wc -l < "$out" 2>/dev/null||echo 0) -lt 106 ]; }; then
      log "3e. GLM $arm test106 评估"
      bash scripts/flash_study/launch_glm_arm.sh --arm "$arm" --skill "$skill_file" --budget 16384 \
        --out "$out" --trace-dir "$GLM_BASE/trace_${arm}_16384" 2>&1 | tee "$LOG_DIR/glm_${arm}_eval.log"
      plog "3e. GLM $arm 评估完成"
    fi
  done

  set_state glm_done "true"
  log "Phase 3 完成"
  set_state phase "P4_crossmodel"
}

# ═══════════════════════════════════════════════════════════════════════════
# Phase 4: 跨模型分析
# ═══════════════════════════════════════════════════════════════════════════
phase4_crossmodel() {
  log "=== Phase 4: 跨模型研究分析 ==="
  python3 -u scripts/flash_study/crossmodel_analysis.py 2>&1 | tee "$LOG_DIR/crossmodel_analysis.log"
  plog "4. 跨模型分析完成 → $BASE/crossmodel_report.md"
  set_state crossmodel_done "true"
  set_state phase "DONE"
  log "═══ 整夜编排全部完成 ═══"
  cat "$STATE_FILE"
}

# ── 主循环 ──
log "整夜自主科研编排器启动. 当前 phase=$(get_state phase)"
while true; do
  PHASE=$(get_state phase)
  case "$PHASE" in
    P1_flash_finish)  phase1_flash ;;
    P2_pro)           phase2_pro ;;
    P3_glm)           phase3_glm ;;
    P4_crossmodel)    phase4_crossmodel ;;
    DONE)
      log "✅ 全部四阶段完成."
      cat "$STATE_FILE"
      break
      ;;
    *) log "未知 phase: $PHASE"; break ;;
  esac
  # 每阶段后记录进度
  plog "── 阶段 $PHASE 完成, state 已更新 ──"
done
rm -f "$LOCK_FILE"
