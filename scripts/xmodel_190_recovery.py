#!/usr/bin/env python3
"""#190 恢复 + 冻结编排器 (Pro net_gate) — 复用已落盘合法结果, 不重训。

背景 (Issue #190/#186):
  旧引擎内层以 submit_ts 计墙钟 → 8-worker 队列里"尚未开始"的题被误判 wall-clock-timeout。
  Pro net_gate 的 iter1/iter2 各 ~70% val 题被打成 cand_infra (271/284), best_net.n_valid=0,
  门控 "KEEP PREV" 无意义。本脚本用**新派生墙钟代码**重评脏轮的 val (salvage: 只重评 infra 题,
  复用合法题), 不改原始产物 (iter{t}_state.json / net_val_iter{t}.jsonl 原样保留, 新结果覆盖到
  同一 run 目录为其"恢复后的正式结果"), 再按统一 Validation 口径冻结最佳 Skill。

执行阶段 (本脚本串联, 每阶段可单独 dry-run):
  PREFLIGHT  校验: iter3 已 done + skill_iter3.md 存在; 旧 PID 已退出 (单进程引擎, 不可并发)。
  RECOVER    --resume_run <run> --recovery_rounds 1,2,3 --net_gate 1 --skip_test 1
             → 新代码 salvage 重评 iter1/2/3，得出真实 net, 选 best_S (不重训, 不跑 Test)。
  FREEZE     --resume_run <run> --skip_test 1 --finalize_best_as_test_cache 1
             → 用冻结 best_S 全量重评 val，重建复核口径 test S₀ cache (frozen_test_s0_cache.json)。
             (RECOVER 已写完 tf_global_skill.md = best_S; FREEZE 只读它，不再跑训练循环)
  TEST       独立 formal Test: eval_independent(best_S) on test 2765 (非路由, 撤 Oracle 泄漏)，
             与 S₀ (pro_test_s0_cache) 配对 → McNemar + CI + 净收益。~2765 calls。
             TEST 是否随本脚本自动跑由 --with_test 决定 (默认 0 → 先只到 FREEZE 落盘，Test 留作
             已授权预算下的独立一步，便于核验冻结产物后再启动)。

参数从 configs/models_aimp.local.yaml 读 deepseek-v4-pro key, 仅注入本进程 env, 绝不打印。

用法:
  # dry-run (只做 PREFLIGHT, 不调 API)
  python scripts/xmodel_190_recovery.py --dry_run 1
  # 完整恢复至冻结 (Iter3 done 且旧进程退出后)
  python scripts/xmodel_190_recovery.py --stage recover --stage freeze
  # 含 formal Test
  python scripts/xmodel_190_recovery.py --stage recover --stage freeze --with_test 1
"""
import argparse
import os
import subprocess
import sys

import yaml

ROOT = "/data/zhuldz/lunwen"
OUT = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"
EVOLVER = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
PY = ROOT + "/lunwen/bin/python3"
PRO_BASE_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"
# 旧 Pro net_gate 运行 (iter1/2 脏轮 + iter3 待落盘)。恢复结果写回此 run 目录。
DEFAULT_RUN = ROOT + "/outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036"

# 内外层墙钟顺序: 内(单题派生) < 外(批次兜底)。新引擎已从 env 读取, 此处显式锁定防环境漂移。
ENV_WALLS = {"TF_RUN_ONE_WALL_SEC": "2400", "TF_EVAL_FUT_WALL_SEC": "2700"}
# per-attempt socket 超时 (后端默认 300s)。5 次尝试 × (300 + backoff) ≈ 内层 2400s 之内 → 不打架。
# 保持默认, 不改; 仅在此注释冻结 (D: 重点解决资源释放/排队计时, 而非增大 timeout)。


def _inject_pro_env():
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = PRO_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-pro"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)        # Pro 不发 AIGC-USER (与 S₀ runner 一致)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    for k, v in ENV_WALLS.items():
        os.environ[k] = v


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ProcessLookupError, ValueError):
        return False


def preflight(run_dir, force):
    """校验 Iter3 已 done + skill_iter3.md 存在 + 旧进程退出。返回 (ok, msgs)。"""
    ok, msgs = True, []
    st3 = os.path.join(run_dir, "iter3_state.json")
    sk3 = os.path.join(run_dir, "skill_iter3.md")
    import json
    if not os.path.exists(st3):
        ok = False; msgs.append(f"❌ iter3_state.json 缺失 → Iter3 未落盘 ({st3})")
    else:
        st = json.load(open(st3, encoding="utf-8"))
        ph = st.get("phase")
        if ph != "done":
            ok = False; msgs.append(f"❌ iter3 phase={ph} ≠ done → Iter3 未完成")
        else:
            msgs.append(f"✅ iter3 done (accepted={st.get('accepted')}, "
                        f"best_net.n_valid={(st.get('best_net') or {}).get('n_valid')})")
    if not os.path.exists(sk3):
        ok = False; msgs.append(f"❌ skill_iter3.md 缺失 ({sk3})")
    else:
        msgs.append(f"✅ skill_iter3.md 存在 ({len(open(sk3, encoding='utf-8').read())} chars)")
    # 旧进程检测: 单进程运行, 不可并发。live 进程分两种名: launcher
    # (xmodel_evolver_pro_launch.py) + 其 transient 子进程 (tf_skill_optimizer_appsplus.py)。
    # launcher 在 iter 间对子进程 wait 时, 子进程可能瞬时不在 → 必须同时按 launcher 名判活。
    # 排除 pgrep 自身命令行 (本脚本/grep 含关键字的自匹配)。
    out_dir_name = os.path.basename(run_dir)
    me = str(os.getpid())
    try:
        _ps = subprocess.run(["pgrep", "-af", "xmodel_evolver_pro_launch"], capture_output=True, text=True).stdout
        _ps += subprocess.run(["pgrep", "-af", "tf_skill_optimizer_appsplus"], capture_output=True, text=True).stdout
        live = []
        for l in _ps.splitlines():
            toks = l.split(None, 1)
            if not toks or toks[0] == me:
                continue
            if "xmodel_190_recovery" in l or "pgrep" in l:
                continue  # 本脚本自身 / 探测命令
            if (out_dir_name in l) or ("xmodel_evolver_pro_netgate_restart" in l and "tf_skill" in l) \
                    or l.lstrip().startswith(toks[0] + " python") and "xmodel_evolver_pro_launch" in l:
                live.append(l)
        if live and not force:
            ok = False
            msgs.append("❌ 仍有引擎/launcher 进程在用该 run (单进程, 不可并发):\n   "
                        + "\n   ".join(l[:130] for l in live))
        elif live:
            msgs.append("⚠ 仍检测到引擎进程, 但 --force 1 → 继续 (风险 并发抢同一 run 目录)")
        else:
            msgs.append("✅ 无并发引擎/launcher 进程")
    except Exception as e:
        msgs.append(f"⚠ pgrep 失败 ({e}), 跳过并发检查")
    return ok, msgs


def _base_argv(run_dir):
    return [
        PY, EVOLVER,
        "--s0", S0_SKILL,
        "--split_dir", SPLIT_DIR,
        "--s0_cache_train", os.path.join(OUT, "train_s0_cache.json"),
        "--s0_cache_val", os.path.join(OUT, "pro_val_s0_cache.json"),
        "--s0_cache_test", os.path.join(OUT, "pro_test_s0_cache.json"),
        "--covering", "1", "--seed", "42", "--train_n", "70", "--iters", "3", "--g", "4",
        "--net_gate", "1",
        "--resume_run", run_dir,
    ]


def run_stage(name, extra, run_dir, log_path):
    argv = _base_argv(run_dir) + extra
    print(f"\n{'='*60}\n[#190 {name}] {' '.join(argv[2:])}\n{'='*60}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = "/data/zhuldz/skillopt" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n{'='*60}\n[#190 {name}] {' '.join(argv[2:])}\n{'='*60}\n")
        lf.flush()
        p = subprocess.run(argv, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[#190 {name}] 退出码={p.returncode} (日志追加 {log_path})", flush=True)
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=DEFAULT_RUN)
    ap.add_argument("--stage", action="append", default=[],
                    choices=["recover", "freeze", "test"])
    ap.add_argument("--dry_run", type=int, default=0)
    ap.add_argument("--force", type=int, default=0, help="1=忽略并发进程检查 (危险, 单进程引擎不可并发)")
    ap.add_argument("--with_test", type=int, default=0,
                    help="1=在 recover+freeze 后自动跑 formal Test (~2765 calls); 0=只到冻结落盘")
    args = ap.parse_args()

    if not args.stage:
        args.stage = ["recover", "freeze"]

    ok, msgs = preflight(args.run_dir, args.force)
    print("[#190 PREFLIGHT]")
    for m in msgs:
        print("  " + m)
    if args.dry_run:
        print("\n[dry_run] 仅 PREFLIGHT, 不调 API。阶段计划: " + ", ".join(args.stage)
              + (f" + TEST" if args.with_test else ""))
        sys.exit(0 if ok else 2)
    if not ok:
        print("\n❌ PREFLIGHT 未通过 → 中止 (用 --force 1 跳过并发检查; Iter3 未落盘则须等其完成)")
        sys.exit(2)

    _inject_pro_env()
    log_path = os.path.join(args.run_dir, "recovery_190.log")
    rc = 0
    if "recover" in args.stage:
        rc = run_stage("RECOVER", ["--skip_test", "1", "--recovery_rounds", "1,2,3"], args.run_dir, log_path)
        if rc != 0:
            print("❌ RECOVER 失败 → 停止"); sys.exit(rc)
    if "freeze" in args.stage:
        rc = run_stage("FREEZE", ["--skip_test", "1", "--finalize_best_as_test_cache", "1"], args.run_dir, log_path)
        if rc != 0:
            print("❌ FREEZE 失败 → 停止"); sys.exit(rc)
    if args.with_test and "test" in args.stage:
        rc = run_stage("TEST", [], args.run_dir, log_path)   # 无 --skip_test → 跑完整 Test 块
        if rc != 0:
            print("❌ TEST 失败"); sys.exit(rc)
    print("\n[#190] 编排完成: " + ", ".join(args.stage)
          + (f" (+TEST, with_test=1)" if args.with_test else ""))
    print(f"  产物目录: {args.run_dir}")
    print(f"  日志: {log_path}")


if __name__ == "__main__":
    main()
