#!/usr/bin/env python3
"""统一正式 Test 评测 runner (0 协议改动, 仅对齐 eval-time 口径)。

目的 (2026-12-07 用户指令): GLM 线正式 Test 三步 —— S₀ / SkillOpt best / Evolver 冻结 Skill。
GLM net_gate Evolver 三轮全 KEEP PREV → 冻结 Skill **逐字节等于** S₀ (`initial.md`, 仅末尾换行
差异)。故:
  - `--arm evolved` 与 `--arm s0` 的推理配置 (system prompt + backend/env/patches) 若一致 →
    直接复用同一份结果, 不重复烧 API; 并在 summary 写明"本版本 Evolver 未实现 Skill 更新"。
  - SkillOpt best 独立跑, 不改任何参数。

为什么不能直接用 `rq3_b_eval_test_s0.py`: 它缺 GLM 必需的 (a) `--stream` 流式补丁、(b)
`glm_thinking_off_patch` 服务端思考关闭、(c) boltonsplit 路径 (其 SPLIT_DIR 写死 capped,
虽 id 集 == bolton test 2765 但口径以 bolton 为准)。GLM SkillOpt/S₀ 均 thinking-off + 流式
(cap 3800), 故本 runner 的 **eval-time 口径与训练完全一致**:
  enable_thinking=False + stream=True + max_tokens=3800 + temperature=0.0 + boltonsplit(test,truncate)。

输出 (--out-dir 下):
  test_s0_cache.json         S₀ arm 逐题 (2765, dict by id)
  test_s0_summary.json
  arm_{evolved,skillopt}_test_cache.json   对应 arm 逐题 (evolved 默认 == s0 结果)
  arm_{...}_test_summary.json
  calls_*.jsonl             逐调用日志 (usage/latency/attempt)

冗余: 每 arm 的 cache 是同一逻辑评测 − 仅 system prompt 不同。若 arm skill 字节==S₀ 且
后端一致 → 直接复制 S₀ 结果 (写明 provenance), 不重新调用。

用法 (key 从 configs/models_aimp.local.yaml 读, 仅入内存, 不打印/不落盘):
  python scripts/rq3_run_eval_test_s0.py --model glm-5.2 --arm s0 --rpm 12 --workers 4
  python scripts/rq3_run_eval_test_s0.py --model glm-5.2 --arm skillopt \
      --skill outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md --rpm 12 --workers 4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

ROOT = "/data/zhuldz/lunwen"
SKILLOPT = "/data/zhuldz/skillopt"
EVOLVER = os.path.join(ROOT, "rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py")
SPLIT_DIR = os.path.join(ROOT, "data/appsplus_seed42_boltonsplit")
S0_PATH = os.path.join(SKILLOPT, "skillopt/envs/appsplus/skills/initial.md")

MODEL_ROUTE = {
    # eval-time 路由 + aigc-user (AIMP 专有端点用 "midea"); key 运行时从 yaml 注入
    "glm-5.2": {"base_url": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1", "aigc_user": "midea"},
    "deepseek-v4-pro": {"base_url": "https://aimpapi.midea.com/t-aigc/llm-openai-api", "aigc_user": ""},
}


def _load_evolver():
    spec = importlib.util.spec_from_file_location("tf_evolver", EVOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def classify_fail(s: str) -> str:
    s = (s or "").lower()
    if "truncated(" in s:
        # #201: 截断降级 → 当 infra 处理 (走 resubmit 补跑; 用尽 3 次仍截断则落盘 infra,
        # 因 agent_ok=False 被排除在 hard_rate 之外, 不污染有效池)。
        return "truncated"
    if "429" in s or "rate limit" in s or "too many requests" in s:
        return "429"
    if "http 5" in s or "internalservererror" in s or "api_error" in s:
        return "5xx"
    if "timed out" in s or "timeout" in s:
        return "timeout"
    if "remote end closed" in s or "connection" in s or "urlerror" in s:
        return "conn"
    if "qwen chat call failed after" in s:
        return "api_exhausted"
    return "model"


def arm_files(out_dir: str, arm: str):
    if arm == "s0":
        return (os.path.join(out_dir, "test_s0_cache.json"),
                os.path.join(out_dir, "test_s0_summary.json"),
                os.path.join(out_dir, "calls_test_s0.jsonl"))
    return (os.path.join(out_dir, f"arm_{arm}_test_cache.json"),
            os.path.join(out_dir, f"arm_{arm}_test_summary.json"),
            os.path.join(out_dir, f"calls_arm_{arm}.jsonl"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", choices=["s0", "skillopt", "evolved"], required=True)
    ap.add_argument("--skill", default="", help="该 arm 的 system prompt (s0/default→initial.md)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--rpm", type=int, default=12)
    ap.add_argument("--burst", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384, help="GLM S₀/SkillOpt 训练口径 16384")
    ap.add_argument("--min-workers", type=int, default=2)
    ap.add_argument("--degrade-after-bad", type=int, default=25)
    ap.add_argument("--pause-after-bad", type=int, default=80)
    # stream + thinking-off 默认开 (GLM 训练口径); pro 可关
    ap.add_argument("--thinking-off", type=int, default=1)
    ap.add_argument("--stream", type=int, default=1)
    ap.add_argument("--only-ids", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show-serialized", action="store_true")
    a = ap.parse_args()

    if a.model not in MODEL_ROUTE:
        print(f"[rq3test] BLOCKED: 未登记模型 {a.model}", file=sys.stderr)
        return 2
    route = MODEL_ROUTE[a.model]
    if not a.out_dir:
        a.out_dir = os.path.join(ROOT, "outputs/rq3", a.model)

    # skill 内容: s0/evolved 默认 = initial.md; skillopt 必须给 --skill
    if a.arm == "skillopt" and not a.skill:
        print("[rq3test] BLOCKED: --arm skillopt 需要 --skill", file=sys.stderr)
        return 2
    skill_path = a.skill or S0_PATH
    skill = open(skill_path, encoding="utf-8").read()

    cache_path, summary_path, log_path = arm_files(a.out_dir, a.arm)

    # ── 等价短路: evolved 且 skill 内容==S₀ → 直接复用 S₀ cache, 不烧 API ──
    if a.arm == "evolved":
        s0_cache, s0_summary, _ = arm_files(a.out_dir, "s0")
        s0_txt = open(S0_PATH, encoding="utf-8").read()
        # 仅末尾换行差异视为同一推理配置 (system prompt 语义一致)
        equiv = skill.rstrip("\n") == s0_txt.rstrip("\n")
        if equiv and os.path.exists(s0_cache):
            os.makedirs(a.out_dir, exist_ok=True)
            shutil.copyfile(s0_cache, cache_path)
            s0s = json.load(open(s0_summary, encoding="utf-8")) if os.path.exists(s0_summary) else {}
            rep = {
                "arm": "evolved", "model": a.model, "status": "EQUIVALENT_TO_S0",
                "note": ("本版本 net_gate Evolver 三轮全 KEEP PREV → 冻结 Skill 等于 S₀; "
                         "推理配置与 S₀ 完全一致, 直接复用 S₀ 逐题结果, 不重复 API 调用。"
                         "本版本未实现 Skill 更新 (final Skill == S₀)。"),
                "evolved_skill_path": os.path.abspath(skill_path),
                "s0_skill_path": S0_PATH,
                "reused_from": os.path.abspath(s0_cache),
                "s0_summary_snapshot": {k: s0s.get(k) for k in
                                        ("n_cache", "n_hard_pass", "hard_rate", "max_tokens",
                                         "thinking", "stream")},
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            json.dump(rep, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"[rq3test] arm=evolved 等价 S₀ → 复用 {s0_cache} → {cache_path} (0 请求)")
            return 0
        if not equiv:
            print("[rq3test] WARN: evolved skill 与 S₀ 不等价 → 需实跑 evolved arm", file=sys.stderr)

    # ── 环境 (key 仅入内存) ──
    import yaml
    prov = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"), encoding="utf-8"))
    prov = prov["providers"][a.model]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = route["base_url"]
    os.environ["QWEN_CHAT_MODEL"] = a.model
    if route["aigc_user"]:
        os.environ["QWEN_CHAT_AIGC_USER"] = route["aigc_user"]
    else:
        os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false" if a.thinking_off else "true"
    os.environ["QWEN_CHAT_MAX_RPM"] = str(a.rpm)
    os.environ["QWEN_CHAT_BURST"] = str(a.burst)
    os.environ["QWEN_CHAT_TIMEOUT_SECONDS"] = "600"
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    sys.path.insert(0, SKILLOPT)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))

    ev = _load_evolver()
    from skillopt.model import qwen_backend  # noqa: E402
    qwen_backend.TARGET_CONFIG = qwen_backend._initial_config("target")

    if a.stream:
        import qwen_stream_patch  # noqa: E402
        qwen_stream_patch.install(qwen_backend, enabled=True)
    import trunc_capture_patch  # noqa: E402
    trunc_capture_patch.install(qwen_backend)
    import trunc_gate  # noqa: E402  #201 截断闸门
    _thinking_runtime = "server_default"
    if a.thinking_off:
        import glm_thinking_off_patch  # noqa: E402
        glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
        _thinking_runtime = {"chat_template_kwargs": {"enable_thinking": False}}

    cfg = qwen_backend.TARGET_CONFIG
    token_key = "max_completion_tokens" if cfg.use_max_completion_tokens else "max_tokens"
    serialized = {"model": cfg.deployment, "base_url": cfg.base_url,
                  token_key: min(a.max_tokens, cfg.max_tokens), "stream": bool(a.stream),
                  "temperature": cfg.temperature,
                  "thinking": ({"chat_template_kwargs": {"enable_thinking": True}}
                               if cfg.enable_thinking else _thinking_runtime)}
    if serialized["model"] != a.model:
        print(f"[rq3test] BLOCKED: 生效 model={serialized['model']} ≠ 请求 {a.model}", file=sys.stderr)
        return 2
    if a.show_serialized:
        print(f"[rq3test] serialized: {json.dumps(serialized, ensure_ascii=False)}")

    test_items = ev.load_split(SPLIT_DIR, "test", truncate=True)
    only = {s.strip() for s in (a.only_ids or "").split(",") if s.strip()}
    items = [it for it in test_items if str(it["id"]) in only] if only else test_items

    os.makedirs(a.out_dir, exist_ok=True)
    stage = f"rq3test_{a.arm}"
    print(f"[rq3test] arm={a.arm} model={a.model} test_n={len(items)}/{len(test_items)} "
          f"skill={os.path.basename(skill_path)}({len(skill)}B)")
    print(f"[rq3test] serialized: {json.dumps(serialized, ensure_ascii=False)}")
    print(f"[rq3test] out: {cache_path}")
    if a.dry_run:
        print("[rq3test] dry-run: 0 请求")
        return 0

    cnt = {"429": 0, "5xx": 0, "timeout": 0, "conn": 0, "api_exhausted": 0, "model": 0,
           "truncated": 0}
    lock = threading.Lock()
    orig_post = qwen_backend._post_chat_completion

    def _post_counted(payload, timeout, config):
        try:
            return orig_post(payload, timeout, config)
        except Exception as e:  # noqa: BLE001
            k = classify_fail(repr(e))
            with lock:
                cnt[k] = cnt.get(k, 0) + 1
            raise

    qwen_backend._post_chat_completion = _post_counted

    def _one(it):
        t0 = time.time()
        trunc_capture_patch.reset()          # #201: 逐题清空线程本地记账, 使 last() 只属本次
        r = ev.run_one(it, skill, stage)
        # #201 截断闸门: 传输层已抓到 finish_reason; 这里消费它, 把"未通过但本次被截断"的
        # 疑似假失败降级为 infra (绝不翻 hard1→hard0, 截断≠答错)。见 scripts/trunc_gate.py。
        # 注意: run_one 内部在 wall-* worker 线程读 last()/totals() 并回填 r["_trunc"] —— 因
        # trunc_capture_patch 是 threading.local, 外层 _one 线程直接读 last() 恒为空 (假阴性)。
        _trunc_meta = r.get("_trunc") or {}
        _tr = {"finish_reason": _trunc_meta.get("finish_reason")}
        _tr_usage = _trunc_meta.get("trunc_usage") or {}
        r, _demoted = trunc_gate.apply(
            r, _tr.get("finish_reason"),
            _tr_usage.get("completion_tokens"), a.max_tokens)
        if _demoted:
            with lock:
                cnt["truncated"] = cnt.get("truncated", 0) + 1
        _tot = _trunc_meta.get("totals") or {}  # item 级 token (含所有 attempt), worker 线程回填
        usage = {"prompt_tokens": _tot.get("prompt_tokens"),
                 "completion_tokens": _tot.get("completion_tokens")}
        row = {"ts": datetime.now(timezone.utc).isoformat(), "stage": stage,
               "item_id": str(it["id"]), "arm": a.arm, "model": serialized["model"],
               "hard": int(r["hard"]), "pass_rate": r["pass_rate"], "agent_ok": r.get("agent_ok"),
               "fail_reason": str(r.get("fail_reason", ""))[:200],
               "finish_reason": _tr.get("finish_reason"),
               "truncated": bool(r.get("truncated", False)),
               "latency_s": round(time.time() - t0, 2),
               "prompt_tokens": usage.get("prompt_tokens"),
               "completion_tokens": usage.get("completion_tokens"),
               # #196: 服务端注入长流 (Pro 路由, skill-as-system) 可令 ct>max_tokens → 必须显式保留, 勿截断日志。
               }
        with io_lock:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return r

    io_lock = threading.Lock()
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
        print(f"[rq3test] resume: 盘上已有 {len(cache)} 题", flush=True)
    todo = [it for it in items if str(it["id"]) not in cache]

    item_by_id = {str(it["id"]): it for it in items}
    inflight, resubmits = {}, {}
    state = {"workers": a.workers}
    n_done, n_submit, streak_bad = 0, 0, 0

    def finalize():
        pend = set(resubmits) & set(cache)
        return {k: v for k, v in cache.items() if k not in pend} if pend else cache

    def dump():
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(finalize(), f, ensure_ascii=False)

    def submit(out, it, pool):
        nonlocal n_submit
        n_submit += 1
        out[str(it["id"])] = pool.submit(_one, it)

    ex = ThreadPoolExecutor(max_workers=state["workers"])
    for it in todo:
        submit(inflight, it, ex)
    try:
        while inflight:
            done = next(as_completed(list(inflight.values())))
            qid = next(k for k, f in inflight.items() if f is done)
            del inflight[qid]
            n_done += 1
            try:
                r = done.result()
            except Exception as e:  # noqa: BLE001
                r = {"id": qid, "hard": 0, "pass_rate": -3.0, "agent_ok": False,
                     "fail_reason": f"exception: {e!r}"[:300]}
            cache[qid] = r
            kind = "model" if r.get("agent_ok") else classify_fail(r.get("fail_reason", ""))
            if not r.get("agent_ok") and kind != "model":
                k = resubmits.get(qid, 0)
                if k < 3:
                    resubmits[qid] = k + 1
                    del cache[qid]
                    submit(inflight, item_by_id[qid], ex)
                streak_bad += 1
            else:
                streak_bad = 0
            if streak_bad and streak_bad % a.degrade_after_bad == 0 and state["workers"] > a.min_workers:
                new_w = max(a.min_workers, round(state["workers"] * 0.75))
                print(f"[rq3test] ⚠️ DEGRADE {state['workers']}→{new_w} workers "
                      f"(连续 {streak_bad} 次补跑失败)", flush=True)
                state["workers"] = new_w
                ex._max_workers = new_w
                streak_bad = 0
            if streak_bad >= a.pause_after_bad:
                print(f"[rq3test] 🛑 CIRCUIT BREAK 连续 {streak_bad} 次补跑失败, 暂停并落盘", flush=True)
                dump()
                break
            if n_done % 5 == 0:
                print(f"[rq3test] {len(finalize())}/{len(items)} final (submitted={n_submit}, "
                      f"resubmits={sum(resubmits.values())}, inflight={len(inflight)}, "
                      f"workers={state['workers']}, err={dict(cnt)})", flush=True)
                dump()
    finally:
        ex.shutdown(wait=True)
    dump()

    split_ids = {str(it["id"]) for it in test_items} if not only else set(item_by_id)
    missing = sorted(split_ids - set(cache), key=int)
    fin = finalize()
    ok = [v for v in fin.values() if v.get("agent_ok")]
    n_hard = sum(int(v["hard"]) for v in ok)
    summ = {
        "arm": a.arm, "model": a.model, "stage": stage,
        "skill_path": os.path.abspath(skill_path), "skill_bytes": len(skill),
        "split_dir": SPLIT_DIR, "max_tokens": a.max_tokens,
        "thinking_off": bool(a.thinking_off), "stream": bool(a.stream),
        "n_split": len(split_ids), "n_cache": len(fin), "n_agent_ok": len(ok),
        "n_agent_fail": len(fin) - len(ok), "missing": missing,
        "n_hard_pass": n_hard, "hard_rate": (n_hard / len(ok)) if ok else None,
        "api_errors": dict(cnt),
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    json.dump(summ, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[rq3test] DONE arm={a.arm} cache={len(fin)}/{len(split_ids)} agent_ok={len(ok)} "
          f"hard_pass={n_hard} rate={summ['hard_rate']} → {summary_path}")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
