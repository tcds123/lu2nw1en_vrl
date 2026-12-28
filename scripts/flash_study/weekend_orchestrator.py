#!/usr/bin/env python3
"""
LiveMathBench 周末自主编排器 (Agent-B)
按任务书决策树自主推进 Flash 主实验 + AR2 + 消融 + 跨模型 + 离线统计.

决策树 (任务书 §3.2):
  AR1 Val 完成且 n_pass > 75 → 冻结 AR1, Test106×3, (条件)Append消融
  AR1 Val 完成且 n_pass <= 75 → 生成 AR2, Val53×3
    AR2 Val n_pass > 75 → 冻结 AR2, Test106×3, Append消融(用AR2诊断)
    AR2 Val <= 75 → 保留父本 E, 复用 E 终评, 停止搜索, 失败分析

状态文件 (W 目录):
  manifest.json — 启动清单/代码版本/命令/路径
  state.json — 当前各任务状态 (原子替换)
  events.jsonl — 事件日志 (追加)
  STATUS.md — 人类可读简报
"""
import os, sys, json, time, datetime, hashlib, subprocess, traceback, signal
import threading

PROJ = "/data/zhuldz/lunwen"
W = f"{PROJ}/outputs/weekend_20261226/livemath"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
EVOLVER_AR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"
T0 = datetime.datetime(2026, 12, 25, 17, 44)
DEADLINE = T0 + datetime.timedelta(hours=48)

os.makedirs(W, exist_ok=True)
os.makedirs(f"{W}/freeze", exist_ok=True)

# ── 状态管理 (原子替换) ──
STATE_PATH = f"{W}/state.json"
EVENTS_PATH = f"{W}/events.jsonl"
STATUS_PATH = f"{W}/STATUS.md"
LOCK = threading.Lock()

def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log_event(evt_type, detail=""):
    """追加事件日志"""
    evt = {"ts": now_str(), "type": evt_type, "detail": detail}
    with open(EVENTS_PATH, "a") as f:
        f.write(json.dumps(evt, ensure_ascii=False) + "\n")
    print(f"[{now_str()}] {evt_type}: {detail}", flush=True)

def save_state(state):
    """原子替换 state.json"""
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.rename(tmp, STATE_PATH)

def write_status(state):
    """写人类可读简报"""
    lines = [f"# LiveMathBench 周末实验 STATUS", f"", f"更新: {now_str()}", f"T₀: {T0}", f"截止: {DEADLINE}", f"剩余: {(DEADLINE-datetime.datetime.now()).total_seconds()/3600:.1f}h", f""]
    for task, info in state.get("tasks", {}).items():
        lines.append(f"## {task}")
        for k, v in info.items():
            lines.append(f"  - {k}: {v}")
        lines.append("")
    with open(STATUS_PATH, "w") as f:
        f.write("\n".join(lines))

def init_state():
    """初始化状态"""
    return {
        "T0": str(T0), "deadline": str(DEADLINE),
        "tasks": {
            "AR1_Val53": {"status": "running", "pid": 25819, "jsonl": f"{EVOLVE_V2}/AR1_val53_32768.jsonl",
                          "progress": "31/53", "detail": "AR1 Val53×3 评测进行中"},
            "chain": {"status": "running", "pid": 14699, "detail": "stageDE链等待AR1完成"},
            "Pro_Evolver": {"status": "running", "pid": 91404, "detail": "Pro Evolver后台, 1550reqs, gate=0"},
            "GLM": {"status": "pending", "detail": "待API冒烟"},
            "AR2": {"status": "pending", "detail": "仅AR1未晋升时生成"},
            "Append_ablation": {"status": "pending", "detail": "仅晋升时做"},
            "Test106_final": {"status": "pending", "detail": "仅晋升后做"},
            "offline_stats": {"status": "pending", "detail": "离线统计+论文表格"},
        }
    }

# ── 进程检查 ──
def pid_alive(pid):
    if not pid: return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False

def jsonl_rows(path):
    if not os.path.exists(path): return 0
    return sum(1 for l in open(path) if l.strip())

def get_n_pass(jsonl_path):
    """读 jsonl 的总 n_pass"""
    if not os.path.exists(jsonl_path): return None
    rows = [json.loads(l) for l in open(jsonl_path) if l.strip()]
    if len(rows) < 53: return None
    return sum(r.get("n_pass", 0) for r in rows)

# ── 核心决策逻辑 ──
PARENT_N_PASS = 75  # 父本 Val53 总正确次数 (75/159)
PARENT_MEAN = 0.4717

def check_ar1_val(state):
    """检查 AR1 Val53 是否完成, 返回 (done, n_pass, mean)"""
    j = f"{EVOLVE_V2}/AR1_val53_32768.jsonl"
    n = jsonl_rows(j)
    if n < 53:
        state["tasks"]["AR1_Val53"]["progress"] = f"{n}/53"
        return False, None, None
    n_pass = get_n_pass(j)
    rows = [json.loads(l) for l in open(j) if l.strip()]
    mean = sum(r["pass_rate"] for r in rows) / len(rows)
    return True, n_pass, mean

def run_stageD_eval():
    """运行配对评价"""
    log_event("stageD_eval", "运行 AR1 vs 父本 配对评价")
    r = subprocess.run([sys.executable, "-I", f"{PROJ}/scripts/flash_study/evolver_ar_stageD_eval.py"],
                       capture_output=True, text=True, cwd=PROJ, timeout=120)
    log_event("stageD_eval_done", f"rc={r.returncode}")
    if r.returncode != 0:
        log_event("stageD_eval_error", r.stderr[-500:] if r.stderr else "no stderr")
    # 读报告
    rep_path = f"{EVOLVE_V2}/evolver_ar_stageD_report.json"
    if os.path.exists(rep_path):
        return json.load(open(rep_path))
    return None

def generate_ar2():
    """生成 AR2 备用候选 (仅 AR1 未晋升时)"""
    log_event("AR2_generate", "生成 AR2 备用候选")
    # AR2 用改进的 revise prompt (Procedure M 加门槛)
    script = f"{PROJ}/scripts/flash_study/evolver_ar_generate_ar2.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=600)
    log_event("AR2_generate_done", f"rc={r.returncode}")
    if r.returncode != 0:
        log_event("AR2_generate_error", r.stderr[-500:] if r.stderr else "no stderr")
    ar2_path = f"{EVOLVER_AR}/candidate_AR2.md"
    if os.path.exists(ar2_path):
        sha = hashlib.sha256(open(ar2_path,'rb').read()).hexdigest()[:8]
        size = os.path.getsize(ar2_path)
        log_event("AR2_generated", f"path={ar2_path} sha={sha} size={size}B")
        return ar2_path, sha, size
    return None, None, None

def eval_candidate_val(cand_path, arm_name):
    """评测候选 Val53×3"""
    log_event("eval_val", f"评测 {arm_name} Val53×3: {cand_path}")
    out = f"{EVOLVE_V2}/{arm_name}_val53_32768.jsonl"
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/unified_eval_3arm.py",
           "--arm", arm_name, "--skill", cand_path,
           "--budget", "32768", "--k", "3", "--split", "val",
           "--thinking", "on", "--route", "flash",
           "--out", out, "--samples-out", out+".samples.jsonl",
           "--trace-dir", f"{EVOLVE_V2}/trace_{arm_name}_val53",
           "--workers", "12"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=14400)
    log_event("eval_val_done", f"{arm_name} rc={r.returncode} rows={jsonl_rows(out)}")
    return out

def run_test106(cand_path, arm_name):
    """Test106×3 终评"""
    log_event("test106", f"终评 {arm_name} Test106×3: {cand_path}")
    out = f"{EVOLVE_V2}/{arm_name}_test106_32768.jsonl"
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/unified_eval_3arm.py",
           "--arm", arm_name, "--skill", cand_path,
           "--budget", "32768", "--k", "3", "--split", "test",
           "--thinking", "on", "--route", "flash",
           "--out", out, "--samples-out", out+".samples.jsonl",
           "--trace-dir", f"{EVOLVE_V2}/trace_{arm_name}_test106",
           "--workers", "12"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=21600)
    log_event("test106_done", f"{arm_name} rc={r.returncode} rows={jsonl_rows(out)}")
    return out

def freeze_candidate(cand_path, arm_name, sha, size, val_n_pass, val_mean, val_report):
    """冻结候选 - 写 freeze 清单"""
    freeze_dir = f"{W}/freeze"
    freeze_file = f"{freeze_dir}/{arm_name}_freeze.json"
    freeze = {
        "arm": arm_name, "cand_path": cand_path, "sha256_8": sha, "size": size,
        "val_n_pass": val_n_pass, "val_mean": val_mean, "parent_n_pass": PARENT_N_PASS,
        "parent_mean": PARENT_MEAN, "promoted": val_n_pass > PARENT_N_PASS,
        "val_report": val_report, "frozen_at": now_str(),
        "test106_status": "pending",
    }
    json.dump(freeze, open(freeze_file, "w"), ensure_ascii=False, indent=2)
    log_event("freeze", f"{arm_name} frozen: val_n_pass={val_n_pass}/{159} promoted={freeze['promoted']}")
    return freeze

# ── 主循环 ──
def main():
    log_event("orchestrator_start", f"T₀={T0} deadline={DEADLINE}")
    state = init_state()
    save_state(state)
    write_status(state)

    # 写 manifest
    manifest = {
        "T0": str(T0), "deadline": str(DEADLINE), "project": PROJ,
        "branch": "for-review-package", "commit": "b1b3506",
        "W_dir": W, "parent_skill": f"{EVOLVER_AR}/../stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md",
        "parent_sha": "37d2bfcc", "parent_val_n_pass": 75, "parent_val_mean": 0.4717,
        "AR1_sha": "2071eb06", "AR1_size": 6953,
        "promotion_rule": "n_pass > 75 (strict, integer total /159)",
        "scripts": ["evolver_ar_stageD_eval.py", "unified_eval_3arm.py", "run_evolver_ar_stageE.sh"],
    }
    json.dump(manifest, open(f"{W}/manifest.json", "w"), ensure_ascii=False, indent=2)

    chain_done = False
    ar2_done = False
    ablation_done = False
    test_done = False
    stats_done = False

    while True:
        # 检查截止
        if datetime.datetime.now() > DEADLINE:
            log_event("deadline_reached", "停止调度, 生成最终报告")
            break

        # ── 检查 AR1 Val53 完成 ──
        ar1_done, ar1_np, ar1_mean = check_ar1_val(state)
        if ar1_done and not chain_done:
            log_event("AR1_val_complete", f"n_pass={ar1_np}/159 mean={ar1_mean:.4f}")
            state["tasks"]["AR1_Val53"]["status"] = "done"
            state["tasks"]["AR1_Val53"]["n_pass"] = ar1_np
            state["tasks"]["AR1_Val53"]["mean"] = round(ar1_mean, 4)

            # 运行配对评价
            rep = run_stageD_eval()

            if ar1_np > PARENT_N_PASS:
                # AR1 晋升!
                log_event("AR1_promoted", f"{ar1_np} > {PARENT_N_PASS}")
                freeze_candidate(f"{EVOLVER_AR}/candidate_AR1.md", "AR1", "2071eb06", 6953,
                                 ar1_np, ar1_mean, rep)
                state["tasks"]["AR1_Val53"]["promoted"] = True
                state["tasks"]["Test106_final"]["status"] = "running"
                save_state(state); write_status(state)
                # Test106 终评
                run_test106(f"{EVOLVER_AR}/candidate_AR1.md", "AR1")
                state["tasks"]["Test106_final"]["status"] = "done"
                test_done = True
                # 消融 (Append)
                state["tasks"]["Append_ablation"]["status"] = "running"
                save_state(state); write_status(state)
                run_append_ablation(rep)
                state["tasks"]["Append_ablation"]["status"] = "done"
                ablation_done = True
            else:
                # AR1 未晋升, 生成 AR2
                log_event("AR1_not_promoted", f"{ar1_np} <= {PARENT_N_PASS}, 生成 AR2")
                state["tasks"]["AR1_Val53"]["promoted"] = False
                state["tasks"]["AR2"]["status"] = "running"
                save_state(state); write_status(state)

                ar2_path, ar2_sha, ar2_size = generate_ar2()
                if ar2_path:
                    # 检查 AR2 是否与 AR1 相同
                    ar1_sha_full = hashlib.sha256(open(f"{EVOLVER_AR}/candidate_AR1.md",'rb').read()).hexdigest()
                    ar2_sha_full = hashlib.sha256(open(ar2_path,'rb').read()).hexdigest()
                    if ar1_sha_full == ar2_sha_full:
                        log_event("AR2_same_as_AR1", "复用 AR1 结果, 不重复评价")
                        state["tasks"]["AR2"]["status"] = "skip_same_as_AR1"
                    else:
                        # 评测 AR2 Val53
                        ar2_out = eval_candidate_val(ar2_path, "AR2")
                        ar2_np = get_n_pass(ar2_out)
                        ar2_rows = [json.loads(l) for l in open(ar2_out) if l.strip()]
                        ar2_mean = sum(r["pass_rate"] for r in ar2_rows)/len(ar2_rows)
                        log_event("AR2_val_complete", f"n_pass={ar2_np}/159 mean={ar2_mean:.4f}")

                        if ar2_np > PARENT_N_PASS:
                            log_event("AR2_promoted", f"{ar2_np} > {PARENT_N_PASS}")
                            freeze_candidate(ar2_path, "AR2", ar2_sha, ar2_size, ar2_np, ar2_mean, None)
                            state["tasks"]["AR2"]["promoted"] = True
                            state["tasks"]["Test106_final"]["status"] = "running"
                            save_state(state); write_status(state)
                            run_test106(ar2_path, "AR2")
                            state["tasks"]["Test106_final"]["status"] = "done"
                            test_done = True
                            # 消融
                            state["tasks"]["Append_ablation"]["status"] = "running"
                            save_state(state); write_status(state)
                            run_append_ablation(None, ar2_path, ar2_sha, ar2_np)
                            state["tasks"]["Append_ablation"]["status"] = "done"
                            ablation_done = True
                        else:
                            log_event("AR2_not_promoted", f"{ar2_np} <= {PARENT_N_PASS}, 保留父本")
                            state["tasks"]["AR2"]["promoted"] = False
                            state["tasks"]["AR2"]["status"] = "done_not_promoted"
                else:
                    state["tasks"]["AR2"]["status"] = "failed_generate"

            chain_done = True
            save_state(state); write_status(state)

        # ── 离线统计 (主实验有结果后) ──
        if chain_done and not stats_done:
            log_event("offline_stats", "开始离线统计与论文表格")
            run_offline_stats(state)
            state["tasks"]["offline_stats"]["status"] = "done"
            stats_done = True
            save_state(state); write_status(state)

        # ── Pro 检查 ──
        if pid_alive(91404):
            state["tasks"]["Pro_Evolver"]["status"] = "running"
        else:
            state["tasks"]["Pro_Evolver"]["status"] = "ended"
            log_event("pro_ended", "Pro Evolver 进程结束")

        # ── 全部完成? ──
        if chain_done and stats_done:
            log_event("all_done", "主实验+统计完成, 生成最终报告")
            run_final_report(state)
            break

        save_state(state); write_status(state)
        time.sleep(120)  # 2分钟巡检

    # 最终报告
    log_event("orchestrator_exit", "编排器退出")
    write_status(state)

def run_append_ablation(ar1_report, ar2_path=None, ar2_sha=None, ar2_np=None):
    """Append 消融: E + 末尾追加条款"""
    log_event("ablation_append", "生成 Append 对照 (E + 末尾追加)")
    # 用诊断生成 Append 候选
    script = f"{PROJ}/scripts/flash_study/evolver_ar_append_ablation.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=600)
    log_event("ablation_append_gen", f"rc={r.returncode}")
    append_path = f"{EVOLVER_AR}/candidate_Append.md"
    if os.path.exists(append_path):
        # 评测 Append Val53
        eval_candidate_val(append_path, "Append")
        # 评测 Append Test106 (任务书: 无论 Val 高低都做 Test)
        run_test106(append_path, "Append")

def run_offline_stats(state):
    """离线统计与论文表格"""
    log_event("offline_stats", "运行离线统计脚本")
    script = f"{PROJ}/scripts/flash_study/weekend_offline_stats.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=300)
    log_event("offline_stats_done", f"rc={r.returncode}")

def run_final_report(state):
    """生成最终报告"""
    log_event("final_report", "生成周末研究报告")
    script = f"{PROJ}/scripts/flash_study/weekend_final_report.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=300)
    log_event("final_report_done", f"rc={r.returncode}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_event("interrupted", "手动中断")
    except Exception:
        log_event("fatal", traceback.format_exc()[-1000:])
    write_status(json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else init_state())
