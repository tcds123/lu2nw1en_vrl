#!/usr/bin/env python3
"""RQ3-D (D1') 回归归因: 185 道历史回归题 × 2 arm 重新生成 (2026-11-30 用户批准, P0)。

⚠️ 这是**重新生成**, 不是恢复历史证据。历史 response 未落盘, 新生成只能用来判断
   "该题在当前模型+skill 下是否重现历史结论", 不能把新代码的错误直接当作历史回归原因。

设计 (与用户批准的口径逐条对应):
- 题集: 原 185 道回归题 (S₀ pass_rate==1 且 Arm1 pass_rate<1, 两 cache 的 agent_ok 交集 2676 内)
- Arm A: 原 S₀ skill (initial.md); Arm B: 原 Arm1 skill (tf_global_skill.md, sha 见 meta)
- 每题每 arm 1 次生成; 同一模型/解码/评测器 (chat_target 默认配置 + _evaluate_d5 + 截断 test_code)
- 逐题配对; 调用顺序固定 armA → armB; 每题 (两个 arm) 完成即落盘, 支持断点恢复
- 落盘: response 全文 / extracted code / hard / pass_rate / fail_reason / error_type / code 执行异常
  / 请求 wall time / token usage / retries / infra 失败; 配对日志按 item 一文件

四分类 (基础设施异常单列, 不进四类):
  pass/fail = 历史回归重现 → 优先诊断
  pass/pass = 未重现
  fail/pass = 方向翻转
  fail/fail = 双失败, 分析失败变化

⚠️ 185 题是按历史回归结果选的诊断集合, 其结果**不能**用于估计 Evolver 在整个测试集上的退化率。

用法 (key 只从环境变量读, 不打印):
  export QWEN_CHAT_API_KEY=...        # 或 AIMP_KEY
  bash scripts/rq3_d_run.sh --ids @outputs/rq3/deepseek-v4-pro/d1p/batch20.ids --ack-batch
  python3 scripts/rq3_d_regress_attribution.py --report      # 0 API, 汇总
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

SKILLOPT = "/data/zhuldz/skillopt"
EVOLVER = "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
SPLIT_DIR = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
S0_SKILL = SKILLOPT + "/skillopt/envs/appsplus/skills/initial.md"
ARMDIR = "/data/zhuldz/lunwen/outputs/rq3/deepseek-v4-pro"
ARM1_SKILL = ARMDIR + "/arm1/run_20261125_154821/tf_global_skill.md"
ARM1_META = ARMDIR + "/arm1_test_combined_meta.json"
OUT = ARMDIR + "/d1p"

ARMS = (("A_s0", S0_SKILL), ("B_arm1", ARM1_SKILL))


def _load_evolver():
    spec = importlib.util.spec_from_file_location("tf_evolver", EVOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _child_main():
    """子进程入口: 读 stdin 的 {item, skill, stage}, 写 stdout 一行 JSON (含 response 全文)。"""
    req = json.load(sys.stdin)
    import threading

    os.environ.setdefault("QWEN_CHAT_TIMEOUT_SECONDS", "240")
    # #141: 共用会话 RQ3 项下的 shell 进程组可能残留 `timeout -s KILL 1/RK` 循环,
    # 会把本进程的子进程 (D5 per-pair driver) 当对象 kill/detach → _evaluate_d5 永久挂起。
    # 子进程脱离该进程组后, 流式读取 (driver 必须 flush) 可看到逐对退化。
    try:
        os.setpgrp()
    except OSError:
        pass
    os.environ["PYTHONUNBUFFERED"] = "1"
    ev = _load_evolver()
    from skillopt.model import qwen_backend
    qwen_backend.TARGET_CONFIG = qwen_backend._initial_config("target")

    attempts = {"n": 0}
    lock = threading.Lock()
    orig = qwen_backend._post_chat_completion

    def _counted(payload, timeout, config):
        with lock:
            attempts["n"] += 1
        return orig(payload, timeout, config)

    qwen_backend._post_chat_completion = _counted

    item, skill, stage = req["item"], req["skill"], req["stage"]
    t0 = time.time()
    rec = {"id": str(item["id"]), "hard": 0, "pass_rate": -3.0, "agent_ok": False,
           "fail_reason": "", "response": "", "code": "", "error_type": "Infra",
           "exec_error": "", "usage": {}, "prompt_tokens": None, "completion_tokens": None}
    try:
        system = ev._build_system(skill)
        user = ev._build_user(item)
        response, usage = ev.chat_target(system=system, user=user, max_completion_tokens=16384,
                                         retries=5, stage=stage, timeout=300)
        rec["response"] = response
        rec["usage"] = usage or {}
        rec["prompt_tokens"] = (usage or {}).get("prompt_tokens")
        rec["completion_tokens"] = (usage or {}).get("completion_tokens")
        r = ev._evaluate_d5(response, item["test_code"], str(item.get("question", "")))
        rec.update({"hard": r["hard"], "soft": r["soft"], "pass_rate": r["pass_rate"],
                    "fail_reason": str(r.get("fail_reason", ""))[:2000],
                    "error_type": r.get("error_type", "") or ("Pass" if r["hard"] else "ModelFail"),
                    "agent_ok": True, "code": r.get("code", "") or ""})
    except Exception as e:  # noqa: BLE001
        rec["fail_reason"] = f"exception: {e!r}"[:2000]
        rec["exec_error"] = repr(e)[:500]
    rec["attempts_http"] = attempts["n"]
    rec["wall_s"] = round(time.time() - t0, 2)
    sys.stdout.write(json.dumps({"_rec": rec}, ensure_ascii=False) + "\n")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read_json(p, d=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def regress_ids(te, c0, a1):
    valid = [k for k in te if k in c0 and k in a1 and c0[k].get("agent_ok") and a1[k].get("agent_ok")]
    return sorted((k for k in valid if c0[k]["pass_rate"] == 1 and a1[k]["pass_rate"] < 1), key=int), len(valid)


def _categories(c0, a1, rA, rB):
    """四分类 + infra 单列。返回 (cat, infra_arms)。"""
    infra = [k for k, r in (("A_s0", rA), ("B_arm1", rB)) if r is None or not r.get("agent_ok")]
    if infra:
        return "infra", infra
    pa, pb = rA["hard"] == 1, rB["hard"] == 1
    return {(True, False): "reproduced", (True, True): "not_reproduced",
            (False, True): "flipped", (False, False): "both_fail"}[(pa, pb)], []


def report(ids_filter=None):
    te = {str(i["id"]): i for i in json.load(open(f"{SPLIT_DIR}/test/items.json", encoding="utf-8"))}
    c0 = _read_json(f"{ARMDIR}/test_s0_cache.json", {})
    a1 = _read_json(f"{ARMDIR}/arm1_test_combined.json", {})
    reg, valid_n = regress_ids(te, c0, a1)
    if ids_filter:
        reg_run = [k for k in reg if k in ids_filter]
    else:
        reg_run = reg
    rows, missing = [], []
    for k in reg_run:
        rA = _read_json(f"{OUT}/items/{k}.A_s0.json")
        rB = _read_json(f"{OUT}/items/{k}.B_arm1.json")
        if rA is None or rB is None:
            missing.append(k)
            continue
        cat, infra = _categories(c0[k], a1[k], rA, rB)
        rows.append({"id": k, "hist_s0_pass": c0[k]["pass_rate"] == 1,
                     "hist_arm1_pass": a1[k]["pass_rate"] == 1,
                     "new_s0_pass": rA.get("hard") == 1, "new_arm1_pass": rB.get("hard") == 1,
                     "cat": cat, "infra_arms": infra,
                     "new_arm1_error_type": rB.get("error_type"),
                     "new_arm1_fail_reason": rB.get("fail_reason", "")[:160],
                     "new_s0_error_type": rA.get("error_type")})
    from collections import Counter
    summ = {"ts": _now(), "target_n": len(reg), "scoped_n": len(reg_run),
            "paired_done": len(rows), "missing": len(missing), "missing_ids": missing,
            "categories": dict(Counter(r["cat"] for r in rows)),
            "reproduced_by_new_arm1_error_type": dict(Counter(
                r["new_arm1_error_type"] for r in rows if r["cat"] == "reproduced")),
            "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/d1p_report.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--base-url", default="https://aimpapi.midea.com/t-aigc/llm-openai-api")
    ap.add_argument("--rpm", type=int, default=12)
    ap.add_argument("--burst", type=int, default=2)
    ap.add_argument("--ids", default="", help="逗号分隔, 或 @文件; 空 = 全部 185")
    ap.add_argument("--ack-batch", action="store_true", help="确认这是工程验收批次 (不据结果决定后续)")
    ap.add_argument("--report", action="store_true", help="0 API: 只做汇总")
    ap.add_argument("--item-timeout", type=int, default=600, help="单 arm 单题 wall-clock 硬超时")
    ap.add_argument("--child", action="store_true", help="内部: 子进程入口, payload 从 stdin 读")
    a = ap.parse_args()

    if a.child:  # 子进程入口: 单次生成 + 评测, stdout 一行 JSON (含 response 全文)
        _child_main()
        return 0

    if a.report:  # 0 API
        sel = a.ids
        if sel.startswith("@"):
            sel = open(sel[1:], encoding="utf-8").read()
        want = [t.strip() for t in sel.replace("\n", ",").split(",") if t.strip()]
        out = report(set(want) if want else None)
        rows = out.pop("rows")
        cols = ("id", "cat", "new_s0_pass", "new_arm1_pass", "new_arm1_error_type")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        if rows:
            print("\n".join("\t".join(str(r[c]) for c in cols) for r in rows))
        return 0

    key = os.environ.get("QWEN_CHAT_API_KEY") or os.environ.get("AIMP_KEY")
    if not key:
        print("[rq3d] BLOCKED: 未设置 QWEN_CHAT_API_KEY / AIMP_KEY", file=sys.stderr)
        return 2
    os.environ["QWEN_CHAT_API_KEY"] = key
    os.environ["QWEN_CHAT_BASE_URL"] = a.base_url
    os.environ["QWEN_CHAT_MODEL"] = a.model
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"
    os.environ["QWEN_CHAT_MAX_RPM"] = str(a.rpm)
    os.environ["QWEN_CHAT_BURST"] = str(a.burst)
    os.environ["QWEN_CHAT_TIMEOUT_SECONDS"] = "240"
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    sys.path.insert(0, SKILLOPT)

    ev = _load_evolver()
    from skillopt.model import qwen_backend  # noqa: E402
    qwen_backend.TARGET_CONFIG = qwen_backend._initial_config("target")
    cfg = qwen_backend.TARGET_CONFIG
    token_key = "max_completion_tokens" if cfg.use_max_completion_tokens else "max_tokens"
    serialized = {"model": cfg.deployment, "base_url": cfg.base_url,
                  token_key: min(16384, cfg.max_tokens), "stream": False,
                  "temperature": cfg.temperature,
                  "thinking": {"chat_template_kwargs": {"enable_thinking": True}}
                  if cfg.enable_thinking else "server_default"}
    if serialized["model"] != a.model:
        print(f"[rq3d] BLOCKED: 生效 model={serialized['model']} ≠ 请求 {a.model}", file=sys.stderr)
        return 2

    te = {str(i["id"]): i for i in json.load(open(f"{SPLIT_DIR}/test/items.json", encoding="utf-8"))}
    true_items = {it["id"]: it for it in ev.load_split(SPLIT_DIR, "test", truncate=True)}
    c0 = _read_json(f"{ARMDIR}/test_s0_cache.json", {})
    a1 = _read_json(f"{ARMDIR}/arm1_test_combined.json", {})
    reg, valid_n = regress_ids(te, c0, a1)
    meta = _read_json(ARM1_META, {})
    # 前置核对: 185 题必须能由 frozen 产物可复现地选出, 且 Arm1 skill 与 meta 一致
    assert len(reg) == 185, f"[rq3d] BLOCKED: 回归题集 {len(reg)} != 185"
    assert valid_n == 2676, f"[rq3d] BLOCKED: 有效配对 {valid_n} != 2676"
    _sha = __import__("hashlib").sha256(open(ARM1_SKILL, "rb").read()).hexdigest()
    assert _sha == meta.get("skill_sha256"), f"[rq3d] BLOCKED: Arm1 skill sha {_sha} != meta {meta.get('skill_sha256')}"

    sel = a.ids
    if sel.startswith("@"):
        sel = open(sel[1:], encoding="utf-8").read()
    want = [s.strip() for s in sel.replace("\n", ",").split(",") if s.strip()]
    todo = [k for k in reg if k in set(want)] if want else reg
    os.makedirs(f"{OUT}/items", exist_ok=True)
    os.makedirs(f"{OUT}/pairs", exist_ok=True)

    import hashlib
    skills = {name: open(path, encoding="utf-8").read() for name, path in ARMS}
    skill_sha = {name: hashlib.sha256(s.encode()).hexdigest() for name, s in skills.items()}
    manifest = {"ts": _now(), "experiment": "D1' regression attribution (regenerate, not restore)",
                "model": a.model, "serialized_request": serialized,
                "split_dir": SPLIT_DIR, "regression_n": len(reg), "valid_paired_n": valid_n,
                "scope_ids": todo, "scope_n": len(todo),
                "arms": {n: {"path": p, "sha256": skill_sha[n], "bytes": len(skills[n])}
                         for n, p in ARMS},
                "arm1_meta_skill_sha256": meta.get("skill_sha256"),
                "arm1_meta_skill_path": meta.get("skill_path"),
                "call_order": "A_s0 -> B_arm1, 逐题串行; 每 arm 完成即落盘",
                "per_arm_timeout_s": a.item_timeout,
                "decoding": {"temperature": 0.0, "enable_thinking": False,
                             "max_completion_tokens": serialized[token_key], "rpm": a.rpm},
                "ack_batch": a.ack_batch,
                "warning": "185 题是历史回归诊断集合; 结果不可用于估计整体退化率或总体效果"}
    with open(f"{OUT}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[rq3d] regression_n={len(reg)} scope_n={len(todo)} model={a.model}")
    print(f"[rq3d] serialized: {json.dumps(serialized, ensure_ascii=False)}")
    print(f"[rq3d] skill sha: {json.dumps(skill_sha)} (meta={meta.get('skill_sha256')})")
    print(f"[rq3d] out: {OUT}")

    log_path = f"{OUT}/calls.jsonl"
    done = 0
    for i, qid in enumerate(todo, 1):
        item = true_items[qid]
        t_item = time.time()
        for arm, skill in skills.items():
            rec_path = f"{OUT}/items/{qid}.{arm}.json"
            if _read_json(rec_path) is not None:
                print(f"[rq3d] {i}/{len(todo)} id={qid} {arm} 已有, 跳过", flush=True)
                continue
            payload = json.dumps({"item": item, "skill": skill,
                                  "stage": f"d1p_{arm.lower()}"}, ensure_ascii=False)
            t0 = time.time()
            try:
                p = subprocess.Popen([sys.executable, "-u", __file__, "--child"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
                try:
                    out, err = p.communicate(payload, timeout=a.item_timeout)
                    rc = p.returncode
                except subprocess.TimeoutExpired:
                    try:  # 整组 TERM→KILL, 不留沙箱残留
                        os.killpg(p.pid, signal.SIGTERM)
                    except OSError:
                        p.kill()
                    try:
                        out, err = p.communicate(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except OSError:
                            p.kill()
                        out, err = p.communicate()
                    out, rc = "", "timeout"
                lines = (out or "").strip().splitlines()
                rec = json.loads(lines[-1])["_rec"] if lines and lines[-1].startswith("{") else None
                stderr_tail = (err or "")[-300:]
            except Exception as e:  # noqa: BLE001
                rec, rc, stderr_tail = None, "launcher_error", repr(e)[:300]
            if rec is None:  # infra: 保留 infra 标记文件 (下次可重跑该 arm)
                rec = {"id": qid, "hard": 0, "pass_rate": -3.0, "agent_ok": False,
                       "fail_reason": f"infra: {stderr_tail}", "error_type": "Infra",
                       "response": "", "code": "", "usage": {}, "exec_error": stderr_tail}
            wall = round(time.time() - t0, 2)
            rec.update({"arm": arm, "skill_sha256": skill_sha[arm],
                        "model": serialized["model"], "decoding": manifest["decoding"],
                        "rc": rc, "wall_s": wall, "ts": _now()})
            tmp = rec_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=2)
            os.replace(tmp, rec_path)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "response"},
                                   ensure_ascii=False) + "\n")
            print(f"[rq3d] {i}/{len(todo)} id={qid} {arm} hard={rec['hard']} "
                  f"et={rec.get('error_type')} {wall}s", flush=True)
            time.sleep(60.0 / max(a.rpm, 1))  # 请求级节流 (串行单请求)
        # 配对日志: 两 arm 都落盘后写 (含联失败/不一致)
        rA = _read_json(f"{OUT}/items/{qid}.A_s0.json")
        rB = _read_json(f"{OUT}/items/{qid}.B_arm1.json")
        if rA is not None and rB is not None:
            cat, infra = _categories(c0[qid], a1[qid], rA, rB)
            pair = {"item_id": qid, "ts": _now(), "cat": cat, "infra_arms": infra,
                    "hist": {"s0_pass": c0[qid]["pass_rate"] == 1, "arm1_hard": a1[qid]["hard"],
                             "arm1_fail_reason": a1[qid].get("fail_reason", "")},
                    "new": {"A_s0": {k: rA.get(k) for k in ("hard", "pass_rate", "agent_ok", "error_type", "wall_s")},
                            "B_arm1": {k: rB.get(k) for k in ("hard", "pass_rate", "agent_ok", "error_type", "wall_s")}},
                    "item_wall_s": round(time.time() - t_item, 2)}
            with open(f"{OUT}/pairs/{qid}.json", "w", encoding="utf-8") as f:
                json.dump(pair, f, ensure_ascii=False, indent=2)
            done += 1
        with open(f"{OUT}/done.txt", "a", encoding="utf-8") as f:
            f.write(f"{qid}\n")

    s = report(set(todo))
    print(json.dumps({k: s[k] for k in ("target_n", "scoped_n", "paired_done", "missing", "categories")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
