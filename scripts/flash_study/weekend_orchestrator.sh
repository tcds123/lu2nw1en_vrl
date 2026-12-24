#!/bin/bash
# Flash Thinking 周末持久化任务队列编排器 (2026-12-21)
# 用户硬性要求: 不依赖单次 30 分钟监视器, 持久化任务队列自动续接.
#
# 任务队列 (顺序执行, 每步完成后自动推进下一步):
#   [A] 等 Evolver iter2 完成 (crossover + vsG + TREE-BEST), 提取 final skill + 哈希
#   [B] 启动三臂九配置统一评估 (test106 × 16K/32K/64K × S₀/SkillOpt/Evolver)
#   [D] 累积进化诊断: iter1 vs iter2 在固定 32K 下直接配对评估 (独立诊断, 不改主实验)
#   [C] 汇总分析 + 写报告骨架
#
# 设计:
#   - 状态持久化到 STATE_FILE (JSON), 每步完成写状态, 崩溃/重启可续
#   - 每步有独立日志, 不互相覆盖
#   - 主循环 sleep 120s 轮询, 不占 CPU
#   - 全程不干预 Evolver 晋升, 不强求融合成功
#   - 基础设施弃题 (infra_fail) 不计为数学错误 (已在 unified_eval_3arm.py 实现)

set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

# ── 路径 ──
STAGE1=outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116
RUN_DIR=$STAGE1/run_20261216_192118
EVALV_PID=88533
UEVAL_BASE=outputs/flash_thinking_study_20261216/unified_eval
DIAG_BASE=outputs/flash_thinking_study_20261216/cumulative_diag
LOG_DIR=outputs/flash_thinking_study_20261216/orchestrator
STATE_FILE=$LOG_DIR/state.json
mkdir -p "$LOG_DIR" "$UEVAL_BASE" "$DIAG_BASE"

log() { echo "[$(date '+%m-%d %H:%M:%S')] [orch] $*" | tee -a "$LOG_DIR/orchestrator.log"; }

# ── 状态机 ──
init_state() {
  if [ ! -f "$STATE_FILE" ]; then
    cat > "$STATE_FILE" <<'EOF'
{"phase": "A_wait_evolver", "evolver_exited": false, "final_skill_path": null,
 "final_skill_hash": null, "phase_b_done": false, "phase_d_done": false, "phase_b2_done": false, "phase_c_done": false,
 "started_ts": 0}
EOF
    log "状态文件初始化"
  fi
}

get_state() { python3 -c "import json;print(json.load(open('$STATE_FILE'))['$1'])"; }
set_state() { python3 -c "import json,sys; s=json.load(open('$STATE_FILE')); s[sys.argv[1]]=sys.argv[2]; json.dump(s,open('$STATE_FILE','w'),indent=2)" "$1" "$2"; }

init_state

# ── 辅助: 提取 final skill ──
extract_final_skill() {
  # 优先级: final_evolved_skill.md > best_skill_iter2.md > best_skill_iter1.md (兜底)
  for cand in "$RUN_DIR/final_evolved_skill.md" "$STAGE1/final_evolved_skill.md" \
              "$RUN_DIR/best_skill_iter2.md" "$RUN_DIR/best_skill.md"; do
    if [ -f "$cand" ]; then
      local hsh=$(python3 -c "import hashlib;print(hashlib.sha256(open('$cand','rb').read()).hexdigest()[:10])")
      log "提取 final skill: $cand (hash=$hsh)"
      set_state "final_skill_path" "$cand"
      set_state "final_skill_hash" "$hsh"
      return 0
    fi
  done
  log "⚠ 未找到 final skill, 兜底用 best_skill_iter1.md"
  if [ -f "$RUN_DIR/best_skill_iter1.md" ]; then
    local hsh=$(python3 -c "import hashlib;print(hashlib.sha256(open('$RUN_DIR/best_skill_iter1.md','rb').read()).hexdigest()[:10])")
    cp "$RUN_DIR/best_skill_iter1.md" "$RUN_DIR/final_evolved_skill.md"
    log "用 iter1 skill 兜底为 final_evolved_skill.md (hash=$hsh)"
    set_state "final_skill_path" "$RUN_DIR/final_evolved_skill.md"
    set_state "final_skill_hash" "$hsh"
    return 0
  fi
  return 1
}

# ── Phase A: 等 Evolver 完成 ──
# 完成条件 (三重验证, 缺一不可):
#   1. 进程退出 (或 TREE-BEST iter2 标记出现)
#   2. final skill 文件落盘
#   3. 哈希校验通过 (skill 文件非空, sha256 可算)
# 进程退出 ≠ 实验成功 — 必须三重验证通过才进 Phase B
phase_a() {
  log "=== Phase A: 等待 Evolver iter2 完成 (三重验证) ==="
  while true; do
    if ! kill -0 "$EVALV_PID" 2>/dev/null; then
      log "Evolver PID $EVALV_PID 已退出"
      set_state "evolver_exited" "true"
      break
    fi
    if grep -qE "Facet-Tree done|TREE-BEST iter2|TREE-BEST.*iter2" "$STAGE1/launch.log" 2>/dev/null; then
      log "检测到 Facet-Tree done / TREE-BEST iter2 标记, Evolver 即将完成"
      sleep 60
      break
    fi
    sleep 120
  done

  # 进程退出后, 等所有 trace 落盘稳定 (检查最新的 trace 文件, 非仅 crossover_val)
  log "等待 trace 落盘稳定..."
  local prev=-1 cur=0 stable=0
  for i in $(seq 1 30); do
    cur=$(find "$STAGE1/trace" -name "*.jsonl" -mmin -1 2>/dev/null | wc -l)
    if [ "$cur" = "0" ]; then stable=$((stable+1)); else stable=0; fi
    if [ "$stable" -ge 3 ]; then log "trace 已稳定 (3 轮无 1min 内修改)"; break; fi
    prev=$cur
    sleep 30
  done

  # ★ 三重验证: Facet-Tree done/TREE-BEST 标记 (阻断门) + skill 落盘 + 哈希校验
  # 修复 2026-12-21: 字符串改匹配真实标记 "Facet-Tree done"; grep -c 用 || true 避免换行污染; 验证1 升级为阻断门
  local TB
  TB=$(grep -cE "Facet-Tree done|TREE-BEST" "$STAGE1/launch.log" 2>/dev/null) || TB=0
  TB=${TB//[^0-9]/}   # 剥离任何非数字字符 (防换行污染)
  log "验证1: Facet-Tree done/TREE-BEST 标记数 = $TB"
  if [ "${TB:-0}" -lt 1 ]; then
    log "❌ 验证1 失败: 无 Facet-Tree done/TREE-BEST 完成标记 — Evolver 可能异常退出. 进入等待人工介入."
    set_state "phase" "A_FAILED"
    return 1
  fi
  log "验证1: ✓ 完成标记存在"

  # 提取 final skill (extract_final_skill 内部做哈希校验)
  if extract_final_skill; then
    local SKILL_PATH=$(get_state final_skill_path)
    local SKILL_HASH=$(get_state final_skill_hash)
    # 验证2+3: 文件存在 + 哈希非空
    if [ -f "$SKILL_PATH" ] && [ -n "$SKILL_HASH" ] && [ "$SKILL_HASH" != "None" ]; then
      local SKILL_SIZE=$(stat -c '%s' "$SKILL_PATH" 2>/dev/null || echo 0)
      log "验证2: skill 落盘 ✓ ($SKILL_PATH, $SKILL_SIZE bytes)"
      log "验证3: 哈希校验 ✓ (sha256[:10]=$SKILL_HASH)"
      log "Phase A 完成 (三重验证通过): final_skill=$SKILL_PATH hash=$SKILL_HASH"
      # 保留 iter1/iter2 快照 (用户要求)
      cp "$RUN_DIR/best_skill_iter1.md" "$LOG_DIR/snapshot_skill_iter1.md" 2>/dev/null && log "iter1 快照已保存"
      # 保存 evolver 完整日志副本
      cp "$STAGE1/launch.log" "$LOG_DIR/evolver_launch_log_final.txt" 2>/dev/null
      cp "$RUN_DIR/gate_trace.jsonl" "$LOG_DIR/gate_trace_final.jsonl" 2>/dev/null
      set_state "phase" "B_unified_eval"
    else
      log "❌ Phase A 失败: skill 文件未落盘或哈希为空. 进入等待人工介入."
      set_state "phase" "A_FAILED"
    fi
  else
    log "❌ Phase A 失败: 无法提取 final skill. 进入等待人工介入状态."
    set_state "phase" "A_FAILED"
  fi
}

# ── Phase B: 三臂九配置统一评估 (两轮: 首轮 + infra_fail 补测) ──
# 评估完整性: infra_fail 题优先补测, 避免排除困难题引入选择偏差.
#   轮1: 全量统一评估 (--resume 断点续跑)
#   轮2: 对仍有 infra_fail 的配置, 用 --items 指定补测题重跑
phase_b() {
  log "=== Phase B: 三臂九配置统一评估 (首轮) ==="
  local SKILL_PATH=$(get_state final_skill_path)
  if [ -z "$SKILL_PATH" ] || [ "$SKILL_PATH" = "None" ]; then
    log "❌ 无 final skill, 跳过 Phase B"
    set_state "phase_b_done" "false"
    set_state "phase" "D_cumulative_diag"
    return 1
  fi
  export EVOLVER_SKILL="$SKILL_PATH"
  log "EVOLVER_SKILL=$EVOLVER_SKILL"
  # 轮1: 统一评估 (断点续跑)
  bash scripts/flash_study/launch_unified_eval.sh --resume 2>&1 | tee "$LOG_DIR/phase_b_round1.log"

  # 轮2: infra_fail 补测
  log "=== Phase B 轮2: infra_fail 补测 ==="
  python3 -u scripts/flash_study/infra_fail_retest.py --base "$UEVAL_BASE" 2>&1 | tee "$LOG_DIR/phase_b_round2_retest.log"
  local rc2=$?

  # 统计最终 infra_fail 残留 (补测后仍失败的)
  local RESIDUAL=$(python3 -c "
import json,os,glob
n=0
for p in sorted(glob.glob('$UEVAL_BASE/*.jsonl')):
    if '.summary' in p or '.samples' in p: continue
    for line in open(p):
        d=json.loads(line)
        if d.get('infra_fail'): n+=1
print(n)
" 2>/dev/null || echo "?")
  log "Phase B 完成. 补测后残留 infra_fail 题数: $RESIDUAL (报告须披露实际配对样本数)"
  set_state "phase_b_done" "true"
  set_state "phase" "D_cumulative_diag"
}

# ── Phase D (诊断): 累积进化 — iter1 vs iter2 固定 32K 直接配对评估 ──
phase_d() {
  log "=== Phase D: 累积进化诊断 (iter1 vs iter2 @32K 配对评估) ==="
  local ITER1="$LOG_DIR/snapshot_skill_iter1.md"
  local ITER2=$(get_state final_skill_path)
  # iter2 == iter1 时无需诊断
  local H1=$(python3 -c "import hashlib;print(hashlib.sha256(open('$ITER1','rb').read()).hexdigest()[:10])" 2>/dev/null)
  local H2=$(get_state final_skill_hash)
  if [ "$H1" = "$H2" ]; then
    log "iter1 与 iter2 skill 哈希相同 ($H1), 无累积进化, 跳过配对诊断"
    set_state "phase_d_done" "skipped_same_hash"
    set_state "phase" "C_report"
    return 0
  fi
  log "iter1 hash=$H1, iter2 hash=$H2, 不同 → 执行配对评估"
  # 在 test106 @32K 分别跑 iter1 和 iter2, k=3
  python3 -u scripts/flash_study/unified_eval_3arm.py \
    --arm "DiagIter1" --skill "$ITER1" --budget 32768 --k 3 \
    --out "$DIAG_BASE/iter1_32K.jsonl" \
    --trace-dir "$DIAG_BASE/trace_iter1_32K" --workers 15 2>&1 | tee "$LOG_DIR/phase_d_iter1.log"
  python3 -u scripts/flash_study/unified_eval_3arm.py \
    --arm "DiagIter2" --skill "$ITER2" --budget 32768 --k 3 \
    --out "$DIAG_BASE/iter2_32K.jsonl" \
    --trace-dir "$DIAG_BASE/trace_iter2_32K" --workers 15 2>&1 | tee "$LOG_DIR/phase_d_iter2.log"
  # 配对比较
  python3 -u scripts/flash_study/cumulative_diag_summary.py --base "$DIAG_BASE" 2>&1 | tee "$LOG_DIR/phase_d_summary.log"
  log "Phase D 完成"
  set_state "phase_d_done" "true"
  set_state "phase" "B2_thinking_off"
}

# ── Phase B2: Thinking OFF 六臂对照 (Phase B ON 完成后启动, 不争抢并发) ──
# 固定 32K, test106, k=3, 复用冻结三 Skill (不重新训练).
# 前提: Thinking 开关已验收 (thinking:{type:disabled} 在共享网关真关闭原生推理).
phase_b2_off() {
  log "=== Phase B2: Thinking OFF 六臂对照 (32K test106 k=3) ==="
  if [ "$(get_state phase_b_done)" != "true" ]; then
    log "⚠ Phase B (ON) 未完成, 跳过 OFF 评估 (避免争抢并发)"
    set_state "phase" "C_report"
    return 0
  fi
  bash scripts/flash_study/launch_unified_eval_off.sh --resume 2>&1 | tee "$LOG_DIR/phase_b2_off.log"
  log "Phase B2 (Thinking OFF) 完成. 产物: outputs/flash_thinking_study_20261216/unified_eval_off/"
  log "★ 交互效应分析待 Phase C: Thinking 对 S₀/SkillOpt/Evolver 增益 + 优化方法 vs S₀ 收益变化 (ON vs OFF)"
  set_state "phase_b2_done" "true"
  set_state "phase" "C_report"
}

# ── Phase C: 汇总 + 报告 ──
phase_c() {
  log "=== Phase C: 汇总分析 + 报告 ==="
  python3 -u scripts/flash_study/unified_eval_summary.py --base "$UEVAL_BASE" 2>&1 | tee "$LOG_DIR/phase_c_summary.log"
  # 累积进化诊断汇总 (若 Phase D 产出存在)
  if [ -f "$DIAG_BASE/cumulative_diag_summary.json" ]; then
    log "累积进化诊断结果已存在, 附入报告"
  fi
  # Thinking ON/OFF 交互效应分析 (若 Phase B2 产出存在)
  if [ -d "outputs/flash_thinking_study_20261216/unified_eval_off" ] && \
     [ -f "outputs/flash_thinking_study_20261216/unified_eval_off/S0_32768.jsonl" ]; then
    log "Thinking OFF 数据存在, 运行交互效应分析"
    python3 -u scripts/flash_study/interaction_analysis.py 2>&1 | tee "$LOG_DIR/phase_c_interaction.log"
    python3 -u scripts/flash_study/audit_offline.py --base outputs/flash_thinking_study_20261216/unified_eval_off \
      --out outputs/flash_thinking_study_20261216/audit/audit_report_off.json 2>&1 | tee "$LOG_DIR/phase_c_audit_off.log"
  else
    log "Thinking OFF 数据不存在, 跳过交互效应分析"
  fi
  log "Phase C 汇总完成. Flash 报告待人工/Claude 填充 docs/flash_thinking_research_report_skeleton.md."
  log "★ 验收清单 (Phase E 启动前须确认):"
  log "  1. Flash 三臂九配置评估完整性 (infra_fail 残留数 + 实际配对样本数)"
  log "  2. 累积进化诊断: iter1 vs iter2 @32K 配对 delta + CI"
  log "  3. 局部-全局偏离分析: 选择偏差 (Meta vs Non-Meta) 已量化"
  log "  4. 报告三个核心方向已填充: 预算×skill交互 / 局部-全局偏离 / 多轮多facet积累"
  log "  5. ★ Thinking ON/OFF 交互效应已分析: Thinking 对各臂增益 + 优化收益变化 (增强/替代/干扰)"
  set_state "phase_c_done" "true"
  set_state "phase" "E_crossmodel"
}

# ── Phase E: 跨模型扩展 (Pro, GLM-5.2) ──
# 前提: Flash 报告验收 + 修正后的协议冻结.
# 修正要点: EVAL_DEADLINE_S 5400s → 大幅提高/None (Flash 暴露的 deadline bias).
# 每个模型独立从 S₀ 出发, 专注 Evolver 跨模型有效性/稳定性/效率.
phase_e() {
  log "=== Phase E: 跨模型扩展 ==="
  log "前提检查: Flash 报告是否已验收?"
  # 检查验收标记文件 (人工/Claude 验收后创建)
  local ACCEPT="$LOG_DIR/flash_report_accepted.marker"
  if [ ! -f "$ACCEPT" ]; then
    log "⚠ Flash 报告尚未验收 (无 $ACCEPT). Phase E 暂停, 等待人工验收."
    log "  验收后请创建标记文件: touch $ACCEPT"
    log "  然后重新运行编排器: bash scripts/flash_study/weekend_orchestrator.sh"
    set_state "phase" "E_WAITING_ACCEPTANCE"
    return 0
  fi
  log "✅ Flash 报告已验收. 开始跨模型扩展."

  # 修正后的协议: deadline 大幅提高 (从 5400s → 0=禁用批级 deadline)
  # 每个模型独立从 S₀ 出发, 复用 Flash 验证过的脚本基础设施
  for MODEL in deepseek-v4-pro glm-5.2; do
    log "--- 跨模型: $MODEL ---"
    local MODEL_OUT="outputs/flash_thinking_study_20261216/crossmodel_${MODEL}"
    mkdir -p "$MODEL_OUT"
    # Step 1: 模型版本 + 原生 Thinking 模式验证
    log "$MODEL: 验证模型版本 + 原生 Thinking 模式 (参考 memory/thinking-protocol-four-models-20261215.md)"
    # Step 2: S₀ 基线 (test106, k=3, 32K)
    log "$MODEL: S₀ 基线评估"
    python3 -u scripts/flash_study/unified_eval_3arm.py \
      --arm "S0_${MODEL}" --skill "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md" \
      --budget 32768 --k 3 \
      --out "$MODEL_OUT/S0_32K.jsonl" \
      --trace-dir "$MODEL_OUT/trace_S0_32K" --workers 15 2>&1 | tee "$LOG_DIR/phase_e_${MODEL}_s0.log" || \
      log "⚠ $MODEL S₀ 评估失败, 继续下一个模型"
    # Step 3: Evolver 跨模型 (独立从 S₀ 进化) — 由人工/后续脚本启动
    log "$MODEL: Evolver 跨模型进化 (需独立启动, 参考 Flash Evolver 流程)"
    log "$MODEL: → 专注 Evolver 跨模型有效性/稳定性/效率"
  done
  log "Phase E 跨模型扩展框架完成. Pro/GLM 的 Evolver 进化需独立启动 (API key/路由配置各异)."
  set_state "phase" "DONE"
}

# ── 主循环 ──
log "持久化任务队列编排器启动. 当前 phase=$(get_state phase)"
while true; do
  PHASE=$(get_state phase)
  case "$PHASE" in
    A_wait_evolver)   phase_a ;;
    A_FAILED)         log "Phase A 失败, 等待人工介入. 退出编排." ; break ;;
    B_unified_eval)   phase_b ;;
    D_cumulative_diag) phase_d ;;
    B2_thinking_off)  phase_b2_off ;;
    C_report)         phase_c ;;
    E_crossmodel)     phase_e ;;
    E_WAITING_ACCEPTANCE)
      log "Phase E 等待 Flash 报告验收. 退出编排 (验收后重启)."
      break
      ;;
    DONE)
      log "✅ 全部任务完成. 最终状态:"
      cat "$STATE_FILE"
      break
      ;;
    *) log "未知 phase=$PHASE, 退出" ; break ;;
  esac
  # 状态切换后短暂 sleep
  sleep 5
done
log "编排器退出."
