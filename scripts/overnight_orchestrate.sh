#!/usr/bin/env bash
# 夜间自动推进 (用户 2026-12-06 "坚持跑一晚上, 不要害怕浪费 api")。
# 幂等: 每次调用检查各阶段产物, 仅在缺失时启动下一阶段; 已运行的不重复启动。
# 不修改冻结协议; 不覆盖历史产物; 共享网关 → GLM 阶段串行 (train→val→skillopt→evolver); Pro 独立长跑。
#
# GLM 阶段链: S₀ train785 → S₀ val394 → SkillOpt(20步) → 失败池 → net_gate Evolver
# Pro: net_gate Evolver (已运行, 仅监控至 3-iter 完成并冻结)
set -u
ROOT=/data/zhuldz/lunwen
cd "$ROOT"
GLM_DIR=outputs/rq3/glm-5.2-s0-thinkingoff_20261206
LOG=$GLM_DIR/_orchestrate.log
BUD=outputs/rq3/xmodel_budget_20261202
ts(){ date '+%F %T'; }
say(){ echo "[$(ts)] $*" | tee -a "$LOG"; }

# ---- 探测辅助 ----
glm_train_n(){ python3 -c "import json;print(len(json.load(open('$GLM_DIR/train_s0_cache.json'))))" 2>/dev/null || echo 0; }
# 只匹配真正的 python 进程 (argv[0] 含 python), 排除编排/bash 自身命令行误匹配:
# pgrep -f 会匹配到调用本脚本的 shell / 巡检 grep 命令; 用 "python ... <模式>" 锚定。
running(){ pgrep -f "python[0-9.]* [^ ]*$1" >/dev/null; }
glm_train_running(){ running "rq3_a_s0_train.py --train-n 785 --model glm-5.2.*glm-5.2-s0-thinkingoff"; }
glm_val_running(){ running "rq3_b_eval_val.py.*glm-5.2-s0-thinkingoff"; }
glm_skillopt_running(){ running "xmodel_skillopt_launch.py --model glm-5.2"; }
glm_evo_running(){ running "xmodel_evolver_glm_launch.py.*glm-5.2-s0-thinkingoff"; }
# Pro net_gate Evolver: 用 pgrep 锚定 python 进程 (robust; PID 会因重启变化, 如 #185 后从 93890→10556)
pro_evo_running(){ pgrep -f "python[0-9.]* -u [^ ]*xmodel_evolver_pro_launch.py" >/dev/null || pgrep -f "python[0-9.]* [^ ]*xmodel_evolver_pro_launch.py" >/dev/null; }
pro_evo_log(){ ls -t outputs/rq3/xmodel_evolver_pro_netgate_restart_*/run.log 2>/dev/null | head -1; }

val_done(){ [ -f "$GLM_DIR/val_s0_cache.json" ] && python3 -c "
import json,sys
d=json.load(open('$GLM_DIR/val_s0_cache.json'))
n=len(d if isinstance(d,list) else d.values())
sys.exit(0 if n>=390 else 1)" 2>/dev/null; }
train_done(){ [ "$(glm_train_n)" -ge 780 ]; }
# GLM SkillOpt 完成判据: 出现 out_root 且 summary.json 存在 (train.py 写 summary 即结束)
glm_skillopt_done(){
  local d
  d=$(ls -d outputs/skillopt_appsplus_glm-5.2_* 2>/dev/null | sort | tail -1)
  [ -n "$d" ] && [ -f "$d/summary.json" ]; }
glm_skillopt_started(){ [ -f "$GLM_DIR/_skillopt_launched" ] || ls -d outputs/skillopt_appsplus_glm-5.2_* >/dev/null 2>&1; }

say "=== orchestrate tick ==="
say "GLM train=$(glm_train_n)/785 train_run=$(glm_train_running&&echo Y||echo N) val_run=$(glm_val_running&&echo Y||echo N) skillopt_run=$(glm_skillopt_running&&echo Y||echo N) evo=$(glm_evo_running&&echo Y||echo N) | skillopt_done=$(glm_skillopt_done&&echo Y||echo N) | pro_evo=$(pro_evo_running&&echo Y||echo N)"

# ---- GLM 阶段推进 (串行) ----
if train_done && ! glm_train_running; then
  if ! val_done && ! glm_val_running; then
    say "GLM train 完成 ($(glm_train_n)/785) → 启动 Val394 (thinking-off, rpm 12)"
    nohup python scripts/glm_s0_run_launch.py --which val --out-dir "$GLM_DIR" \
      --rpm 12 --burst 2 --workers 4 > "$GLM_DIR.val.launch.log" 2>&1 &
    say "  val launcher PID=$!"

  elif val_done && ! glm_skillopt_done; then
    if ! glm_skillopt_running && ! glm_skillopt_started; then
      say "GLM train+val 完成 → 启动 SkillOpt (20步, thinking-off+流式, cap 3800)"
      GLM_SKILLOPT_STREAM=1 nohup python scripts/xmodel_skillopt_launch.py \
        --model glm-5.2 \
        --budget-proposal "$BUD/budget_xmodel_glm_skillopt.json" \
        -- --config configs/appsplus/default_glm.yaml \
        > "outputs/rq3/glm_skillopt_20261206.launch.log" 2>&1 &
      say "  skillopt launcher PID=$!"
      touch "$GLM_DIR/_skillopt_launched"
    else
      say "  GLM SkillOpt 运行中/已存在 out_root, 等待..."
    fi

  elif glm_skillopt_done; then
    say "GLM train+val+SkillOpt 完成 → 构建失败池 (严格 net_gate 契约)"
    python scripts/xmodel_evolver_glm_build_pool.py --out-dir "$GLM_DIR" 2>&1 | tee -a "$LOG"
    if ! glm_evo_running && [ ! -f "$GLM_DIR/_evolver_launched" ]; then
      say "启动 GLM net_gate Evolver (失败池 剔除 infra/哨兵/BAD)"
      nohup python scripts/xmodel_evolver_glm_launch.py \
        --s0-train "$GLM_DIR/train_s0_cache.json" \
        --s0-val "$GLM_DIR/val_s0_cache.json" \
        --out_dir "outputs/rq3/xmodel_evolver_glm_netgate_20261206" \
        --train-n 70 --iters 3 --g 4 --rpm 10 --burst 2 \
        > "outputs/rq3/xmodel_evolver_glm_netgate_20261206.launch.log" 2>&1 &
      say "  glm evolver launcher PID=$!"
      touch "$GLM_DIR/_evolver_launched"
    fi
  fi
fi

# ---- Pro net_gate 监控 (完成即冻结) ----
if pro_evo_running; then
  _PLOG=$(pro_evo_log)
  say "Pro net_gate Evolver alive (PID $(pgrep -f 'xmodel_evolver_pro_launch.py' | tr '\n' ',')) — 进度: $(tail -1 "$_PLOG" 2>/dev/null)"
else
  say "Pro net_gate Evolver 未运行 — 检查产物并冻结 (见 _inprogress)"
fi

say "=== tick done ==="
