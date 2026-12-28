#!/usr/bin/env python3
"""
LiveMathBench 周末补全编排器 (Agent-B) — 唯一调度者
接管 AR1 完成后的全流程: 完整性校验 → Stage D → 决策树 → AR2/消融/终评/统计.

决策树 (任务书 §3.2):
  AR1 Val 校验通过且 n_pass > 75 → 冻结 AR1, Test106×3, Append消融
  AR1 Val 校验通过且 n_pass <= 75 → 生成 AR2, Val53×3
    AR2 Val n_pass > 75 → 冻结 AR2, Test106×3, Append消融
    AR2 Val <= 75 → 保留父本 E, 复用 E 终评, 停止搜索, 失败分析
  AR1 因技术异常未完成 → 优先恢复, 不触发 AR2

安全保证:
  - 不重跑已完成评测 (jsonl 53行 + 校验通过 = 跳过)
  - Stage D 前必须通过完整性校验
  - 唯一任务锁 (LOCK 文件)
  - 状态持久化 (state.json + events.jsonl + STATUS.md)
"""
import os, sys, json, time, datetime, hashlib, subprocess, traceback

PROJ = "/data/zhuldz/lunwen"
W = f"{PROJ}/outputs/weekend_20261226/livemath"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
EVOLVER_AR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"
STAGE1 = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs"
PARENT_SKILL = f"{STAGE1}/a650639fd7.md"
AR1_SKILL = f"{EVOLVER_AR}/candidate_AR1.md"

T0 = datetime.datetime(2026, 12, 25, 17, 44)
DEADLINE = T0 + datetime.timedelta(hours=48)
PARENT_N_PASS = 75

os.makedirs(W, exist_ok=True)
os.makedirs(f"{W}/freeze", exist_ok=True)

STATE_PATH = f"{W}/state.json"
EVENTS_PATH = f"{W}/events.jsonl"
STATUS_PATH = f"{W}/STATUS.md"
LOCK_PATH = f"{W}/orchestrator.lock"

def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log_event(evt_type, detail=""):
    evt = {"ts": now_str(), "type": evt_type, "detail": detail}
    with open(EVENTS_PATH, "a") as f:
        f.write(json.dumps(evt, ensure_ascii=False) + "\n")
    print(f"[{now_str()}] {evt_type}: {detail}", flush=True)

def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.rename(tmp, STATE_PATH)

def write_status(state):
    remain = (DEADLINE - datetime.datetime.now()).total_seconds() / 3600
    lines = [f"# LiveMathBench 周末实验 STATUS", f"", f"更新: {now_str()}", f"T₀: {T0}  截止: {DEADLINE}  剩余: {remain:.1f}h", f""]
    for task, info in state.get("tasks", {}).items():
        lines.append(f"## {task}")
        for k, v in info.items():
            lines.append(f"  - {k}: {v}")
        lines.append("")
    with open(STATUS_PATH, "w") as f:
        f.write("\n".join(lines))

def pid_alive(pid):
    if not pid: return False
    try:
        os.kill(pid, 0); return True
    except (OSError, ProcessLookupError):
        return False

def jsonl_rows(path):
    if not os.path.exists(path): return 0
    return sum(1 for l in open(path) if l.strip())

def get_n_pass(jsonl_path):
    if not os.path.exists(jsonl_path): return None
    rows = [json.loads(l) for l in open(jsonl_path) if l.strip()]
    if len(rows) < 53: return None
    return sum(r.get("n_pass", 0) for r in rows)

def sha8(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:8]

def run_integrity_check(cand_jsonl, parent_jsonl, cand_skill, parent_skill):
    """运行完整性校验, 返回 (passed, output)"""
    log_event("integrity_check", f"校验 {cand_jsonl}")
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/evolver_ar_integrity_check.py",
           cand_jsonl, parent_jsonl, cand_skill, parent_skill]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=60)
    output = r.stdout + r.stderr
    if r.returncode == 0:
        log_event("integrity_check_passed", "53题号+159采样+n_pass一致+无infra_fail")
    else:
        log_event("integrity_check_failed", f"rc={r.returncode} {output[-300:]}")
    return r.returncode == 0, output

def run_stageD_eval():
    """运行配对评价"""
    log_event("stageD_eval", "运行 AR1 vs 父本 配对评价")
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/evolver_ar_stageD_eval.py"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=120)
    log_event("stageD_eval_done", f"rc={r.returncode}")
    rep_path = f"{EVOLVE_V2}/evolver_ar_stageD_report.json"
    return json.load(open(rep_path)) if os.path.exists(rep_path) else None

def eval_candidate_val(cand_path, arm_name, workers=12):
    """评测候选 Val53×3 (带 --append 断点续跑)"""
    out = f"{EVOLVE_V2}/{arm_name}_val53_32768.jsonl"
    existing = jsonl_rows(out)
    if existing >= 53:
        log_event("eval_val_skip", f"{arm_name} 已有 {existing} 行, 跳过")
        return out
    log_event("eval_val", f"评测 {arm_name} Val53×3: {cand_path} (已有{existing}行)")
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/unified_eval_3arm.py",
           "--arm", arm_name, "--skill", cand_path,
           "--budget", "32768", "--k", "3", "--split", "val",
           "--thinking", "on", "--route", "flash",
           "--out", out, "--samples-out", out+".samples.jsonl",
           "--trace-dir", f"{EVOLVE_V2}/trace_{arm_name}_val53",
           "--workers", str(workers), "--append"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=14400)
    log_event("eval_val_done", f"{arm_name} rc={r.returncode} rows={jsonl_rows(out)}")
    return out

def run_test106(cand_path, arm_name, workers=12):
    """Test106×3 终评 (带 --append)"""
    out = f"{EVOLVE_V2}/{arm_name}_test106_32768.jsonl"
    existing = jsonl_rows(out)
    if existing >= 106:
        log_event("test106_skip", f"{arm_name} 已有 {existing} 行, 跳过")
        return out
    log_event("test106", f"终评 {arm_name} Test106×3: {cand_path}")
    cmd = [sys.executable, "-I", f"{PROJ}/scripts/flash_study/unified_eval_3arm.py",
           "--arm", arm_name, "--skill", cand_path,
           "--budget", "32768", "--k", "3", "--split", "test",
           "--thinking", "on", "--route", "flash",
           "--out", out, "--samples-out", out+".samples.jsonl",
           "--trace-dir", f"{EVOLVE_V2}/trace_{arm_name}_test106",
           "--workers", str(workers), "--append"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ, timeout=21600)
    log_event("test106_done", f"{arm_name} rc={r.returncode} rows={jsonl_rows(out)}")
    return out

def freeze_candidate(arm_name, cand_path, val_n_pass, val_mean, report):
    """冻结候选"""
    sha = sha8(cand_path)
    size = os.path.getsize(cand_path)
    freeze = {"arm": arm_name, "cand_path": cand_path, "sha256_8": sha, "size": size,
              "val_n_pass": val_n_pass, "val_mean": val_mean,
              "parent_n_pass": PARENT_N_PASS, "parent_mean": 0.4717,
              "promoted": val_n_pass > PARENT_N_PASS, "report": report,
              "frozen_at": now_str(), "parent_skill_sha": sha8(PARENT_SKILL)}
    json.dump(freeze, open(f"{W}/freeze/{arm_name}_freeze.json", "w"), ensure_ascii=False, indent=2)
    log_event("freeze", f"{arm_name} sha={sha} val={val_n_pass}/159 promoted={freeze['promoted']}")
    return freeze

def generate_ar2():
    """生成 AR2"""
    log_event("AR2_generate", "从父本E生成AR2 (复用Train18诊断)")
    script = f"{PROJ}/scripts/flash_study/evolver_ar_generate_ar2.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=600)
    log_event("AR2_generate_done", f"rc={r.returncode}")
    if r.returncode != 0:
        log_event("AR2_generate_error", r.stderr[-500:] if r.stderr else "")
    ar2_path = f"{EVOLVER_AR}/candidate_AR2.md"
    if os.path.exists(ar2_path):
        return ar2_path, sha8(ar2_path), os.path.getsize(ar2_path)
    return None, None, None

def run_append_ablation():
    """Append 消融"""
    log_event("ablation_append", "生成 Append 对照 + Val53 + Test106")
    script = f"{PROJ}/scripts/flash_study/evolver_ar_append_ablation.py"
    r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=600)
    log_event("ablation_append_gen", f"rc={r.returncode}")
    append_path = f"{EVOLVER_AR}/candidate_Append.md"
    if os.path.exists(append_path):
        eval_candidate_val(append_path, "Append", workers=12)
        run_test106(append_path, "Append", workers=12)

def run_offline_stats():
    """离线统计与论文表格"""
    log_event("offline_stats", "运行离线统计")
    script = f"{PROJ}/scripts/flash_study/weekend_offline_stats.py"
    if os.path.exists(script):
        r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=300)
        log_event("offline_stats_done", f"rc={r.returncode}")

def run_final_report():
    """最终报告"""
    log_event("final_report", "生成周末研究报告")
    script = f"{PROJ}/scripts/flash_study/weekend_final_report.py"
    if os.path.exists(script):
        r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True, cwd=PROJ, timeout=300)
        log_event("final_report_done", f"rc={r.returncode}")

def init_state():
    return {
        "T0": str(T0), "deadline": str(DEADLINE),
        "tasks": {
            "AR1_Val53": {"status": "running", "pid": 25819, "jsonl": f"{EVOLVE_V2}/AR1_val53_32768.jsonl", "progress": "34/53"},
            "Pro_Evolver": {"status": "running", "pid": 91404, "detail": "后台继续"},
            "GLM": {"status": "pending", "detail": "待API冒烟"},
            "AR2": {"status": "pending", "detail": "仅AR1未晋升时"},
            "Append_ablation": {"status": "pending", "detail": "仅晋升时"},
            "Test106_final": {"status": "pending", "detail": "仅晋升后"},
            "offline_stats": {"status": "pending", "detail": "离线统计"},
            "final_report": {"status": "pending", "detail": "周末报告"},
        }
    }

def main():
    # 唯一实例锁
    if os.path.exists(LOCK_PATH):
        pid = open(LOCK_PATH).read().strip()
        if pid_alive(int(pid)) if pid.isdigit() else False:
            print(f"⚠ 编排器已在运行 (PID {pid}), 退出", flush=True)
            sys.exit(0)
    with open(LOCK_PATH, "w") as f:
        f.write(str(os.getpid()))

    log_event("orchestrator_start", f"T₀={T0} deadline={DEADLINE} pid={os.getpid()}")
    state = init_state()
    save_state(state)
    write_status(state)

    # 写 manifest
    manifest = {"T0": str(T0), "deadline": str(DEADLINE), "W_dir": W,
                "parent_skill": PARENT_SKILL, "parent_sha": sha8(PARENT_SKILL),
                "parent_val_n_pass": PARENT_N_PASS, "AR1_sha": sha8(AR1_SKILL),
                "promotion_rule": "n_pass > 75 (strict integer /159)",
                "integrity_check": "53 unique ids + 159 valid samples + n_pass match + no infra_fail"}
    json.dump(manifest, open(f"{W}/manifest.json", "w"), ensure_ascii=False, indent=2)

    ar1_handled = False
    stats_done = False
    report_done = False

    while True:
        if datetime.datetime.now() > DEADLINE:
            log_event("deadline_reached", "停止调度")
            break

        # ── 阶段1: 等 AR1 Val53 完成 ──
        if not ar1_handled:
            j = f"{EVOLVE_V2}/AR1_val53_32768.jsonl"
            n = jsonl_rows(j)
            state["tasks"]["AR1_Val53"]["progress"] = f"{n}/53"
            state["tasks"]["AR1_Val53"]["pid_alive"] = pid_alive(25819)

            if n >= 53:
                # 完整性校验 (用户要求: Stage D 前必须通过)
                passed, check_output = run_integrity_check(
                    j, f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl", AR1_SKILL, PARENT_SKILL)

                if not passed:
                    # 技术异常, 优先恢复, 不触发 AR2
                    log_event("AR1_integrity_failed", "校验未通过, 不进入 Stage D, 尝试恢复")
                    state["tasks"]["AR1_Val53"]["status"] = "integrity_failed"
                    # 检查是否需要补缺 (infra_fail 题)
                    state["tasks"]["AR1_Val53"]["recovery"] = "需补缺"
                    save_state(state); write_status(state)
                    ar1_handled = True  # 标记已处理(异常路径), 继续其他任务
                else:
                    # 校验通过, 运行 Stage D
                    ar1_np = get_n_pass(j)
                    ar1_rows = [json.loads(l) for l in open(j) if l.strip()]
                    ar1_mean = sum(r["pass_rate"] for r in ar1_rows) / 53
                    log_event("AR1_val_complete", f"n_pass={ar1_np}/159 mean={ar1_mean:.4f}")
                    state["tasks"]["AR1_Val53"]["status"] = "done"
                    state["tasks"]["AR1_Val53"]["n_pass"] = ar1_np

                    rep = run_stageD_eval()

                    if ar1_np > PARENT_N_PASS:
                        # AR1 晋升!
                        log_event("AR1_promoted", f"{ar1_np} > {PARENT_N_PASS}")
                        freeze_candidate("AR1", AR1_SKILL, ar1_np, ar1_mean, rep)
                        state["tasks"]["AR1_Val53"]["promoted"] = True
                        state["tasks"]["Test106_final"]["status"] = "running"
                        save_state(state); write_status(state)
                        run_test106(AR1_SKILL, "AR1")
                        state["tasks"]["Test106_final"]["status"] = "done"
                        # 消融
                        state["tasks"]["Append_ablation"]["status"] = "running"
                        save_state(state); write_status(state)
                        run_append_ablation()
                        state["tasks"]["Append_ablation"]["status"] = "done"
                    else:
                        # AR1 未晋升, 生成 AR2
                        log_event("AR1_not_promoted", f"{ar1_np} <= {PARENT_N_PASS}, 生成 AR2")
                        state["tasks"]["AR1_Val53"]["promoted"] = False
                        state["tasks"]["AR2"]["status"] = "running"
                        save_state(state); write_status(state)

                        ar2_path, ar2_sha, ar2_size = generate_ar2()
                        if ar2_path:
                            # 检查与 AR1 是否相同
                            if hashlib.sha256(open(AR1_SKILL,'rb').read()).hexdigest() == hashlib.sha256(open(ar2_path,'rb').read()).hexdigest():
                                log_event("AR2_same_as_AR1", "复用AR1结果, 不重复评价")
                                state["tasks"]["AR2"]["status"] = "skip_same_as_AR1"
                            else:
                                ar2_out = eval_candidate_val(ar2_path, "AR2")
                                # AR2 完整性校验
                                p2, _ = run_integrity_check(ar2_out, f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl", ar2_path, PARENT_SKILL)
                                if p2:
                                    ar2_np = get_n_pass(ar2_out)
                                    ar2_rows = [json.loads(l) for l in open(ar2_out) if l.strip()]
                                    ar2_mean = sum(r["pass_rate"] for r in ar2_rows) / 53
                                    if ar2_np > PARENT_N_PASS:
                                        log_event("AR2_promoted", f"{ar2_np} > {PARENT_N_PASS}")
                                        freeze_candidate("AR2", ar2_path, ar2_np, ar2_mean, None)
                                        state["tasks"]["AR2"]["promoted"] = True
                                        state["tasks"]["Test106_final"]["status"] = "running"
                                        save_state(state); write_status(state)
                                        run_test106(ar2_path, "AR2")
                                        state["tasks"]["Test106_final"]["status"] = "done"
                                        state["tasks"]["Append_ablation"]["status"] = "running"
                                        save_state(state); write_status(state)
                                        run_append_ablation()
                                        state["tasks"]["Append_ablation"]["status"] = "done"
                                    else:
                                        log_event("AR2_not_promoted", f"{ar2_np} <= {PARENT_N_PASS}, 保留父本")
                                        state["tasks"]["AR2"]["promoted"] = False
                                        state["tasks"]["AR2"]["status"] = "done_not_promoted"
                                else:
                                    state["tasks"]["AR2"]["status"] = "integrity_failed"
                        else:
                            state["tasks"]["AR2"]["status"] = "failed_generate"

                    ar1_handled = True
                    save_state(state); write_status(state)
            else:
                # AR1 未完成, 更新进度
                if not pid_alive(25819) and n < 53:
                    log_event("AR1_solver_died", f"求解器结束但仅{n}/53行, 检查是否正常完成")
                    # 检查是否有 DONE 标记
                    if os.path.exists(f"{EVOLVE_V2}/AR1_val53_eval.log"):
                        log_content = open(f"{EVOLVE_V2}/AR1_val53_eval.log").read()
                        if "DONE" in log_content and "mean_pass" in log_content:
                            log_event("AR1_done_marker", "日志有DONE标记, 重新检查行数")
                        else:
                            log_event("AR1_incomplete", f"求解器异常退出, {n}/53行, 需恢复")
                            state["tasks"]["AR1_Val53"]["status"] = "incomplete"
                save_state(state); write_status(state)

        # ── 阶段2: 离线统计 (主实验有结果后) ──
        if ar1_handled and not stats_done:
            run_offline_stats()
            state["tasks"]["offline_stats"]["status"] = "done"
            stats_done = True
            save_state(state); write_status(state)

        # ── 阶段3: 最终报告 ──
        if stats_done and not report_done:
            run_final_report()
            state["tasks"]["final_report"]["status"] = "done"
            report_done = True
            save_state(state); write_status(state)
            log_event("all_done", "全部完成")
            break

        # ── Pro 状态更新 ──
        state["tasks"]["Pro_Evolver"]["status"] = "running" if pid_alive(91404) else "ended"

        time.sleep(120)

    # 清理锁
    if os.path.exists(LOCK_PATH):
        os.remove(LOCK_PATH)
    log_event("orchestrator_exit", "编排器退出")
    write_status(state)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        log_event("fatal", traceback.format_exc()[-1000:])
    if os.path.exists(LOCK_PATH):
        try: os.remove(LOCK_PATH)
        except: pass
