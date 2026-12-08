#!/usr/bin/env python3
"""RQ3-A: 目标模型在 train[:80] 上的 S₀ 基线 (失败池来源) + 逐调用日志。

复用生产代码 `tf_skill_optimizer_appsplus.py` 的 `load_split` / `run_one` / 评测契约,
**不修改该文件**。产出与生产 `train_s0_cache.json` 同构, 可直接作为 RQ3-B 的 `--s0_cache_train`,
失败池 = hard==0 题。

每次调用落一条 JSONL (stage / serialized model / max_tokens / thinking / usage / latency),
弥补 `qwen_backend._chat` 不记 attempt 的盲区 (进程内 retry 仍只能"未观测")。

用法:
    set -a; source configs/.env; set +a
    python3 scripts/rq3_a_s0_train.py --model deepseek-v4-pro --out-dir outputs/rq3/deepseek-v4-pro
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

SKILLOPT = "/data/zhuldz/skillopt"
EVOLVER = "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
# 与 Pro evolver 同 split (boltonsplit: train785/val394/test2765, 排除 BAD_IDS) —
# 保证 S₀ train/val 题集与 Evolver 门控 cache 逐题对齐。旧 capped_seed42 仅 80 train, 不适合作全量。
SPLIT_DIR = "/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit"
S0_PATH = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"

_log_lock = threading.Lock()


def _load_evolver():
    """import 生产模块 (只读); 其 import 期只做 setdefault, 不触网。"""
    spec = importlib.util.spec_from_file_location("tf_evolver", EVOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--out-dir", default="outputs/rq3/deepseek-v4-pro")
    ap.add_argument("--train-n", type=int, default=80)
    # 端点覆盖 (默认 = pro 的 OpenAI 兼容端点, 行为不变)。GLM-5.2 走 AIMP 专有端点 aimp-glm/v1;
    # 评测口径 (run_one / max_tokens / temperature / RPM) 一字不改, 仅换路由。
    ap.add_argument("--base-url", default="https://aimpapi.midea.com/t-aigc/llm-openai-api")
    ap.add_argument("--aigc-user", default="", help="非空则加 AIGC-USER header")
    ap.add_argument("--rpm", type=int, default=20, help="≤30 (用户约束); 与 burst 共同封顶")
    ap.add_argument("--burst", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--only-ids", default="", help="逗号分隔; 只重算这些题, merge 进已有 cache")
    # 复用合格 cache (用户 2026-12-04 指令): 已评过 agent_ok=True 的题不重评, 只补缺失题。
    ap.add_argument("--seed-cache", default="",
                    help="已有 cache (dict id->row 或 list); agent_ok=True 题 seed 进来, 只评缺失")
    # 流式消费 (用户 2026-12-04 批准 B/C): GLM 长思考题在非流式下 read 超时转 infra。
    ap.add_argument("--stream", type=int, default=0,
                    help="1=走流式 SSE 累积读 (透传 read 空闲超时; 纯传输层, 不改模型/解码)")
    # GLM thinking-off (用户裁决 2026-12): 让实际请求体显式携带 enable_thinking=False。
    ap.add_argument("--thinking-off", action="store_true",
                    help="请求体写 chat_template_kwargs.enable_thinking=False (关闭 GLM 服务端思考, "
                         "仅作用于显式安装的进程; 不改 max_tokens/流式/评测口径)")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划, 发 0 次请求")
    a = ap.parse_args()

    key = os.environ.get("QWEN_CHAT_API_KEY") or os.environ.get("AIMP_KEY")
    if not key:
        print("[rq3a] BLOCKED: 未设置 QWEN_CHAT_API_KEY / AIMP_KEY", file=sys.stderr)
        return 2
    os.environ["QWEN_CHAT_API_KEY"] = key
    os.environ["QWEN_CHAT_BASE_URL"] = a.base_url
    os.environ["QWEN_CHAT_MODEL"] = a.model
    if a.aigc_user:
        os.environ["QWEN_CHAT_AIGC_USER"] = a.aigc_user
    else:
        os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"
    os.environ["QWEN_CHAT_MAX_RPM"] = str(a.rpm)
    os.environ["QWEN_CHAT_BURST"] = str(a.burst)
    os.environ.setdefault("QWEN_CHAT_TIMEOUT_SECONDS", "600")  # #135: 允许包装脚本收紧 (单次 HTTP socket 超时)
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    sys.path.insert(0, SKILLOPT)

    ev = _load_evolver()
    from skillopt.model import qwen_backend  # noqa: E402
    qwen_backend.TARGET_CONFIG = qwen_backend._initial_config("target")

    # attempt 计数: 包一层 _post_chat_completion (进程内, 不改只读源码)。
    # 2026-12-04 修正: 改用**线程本地**计数器。_chat_messages_impl 只在失败时才发下一次,
    # run_one 与 worker 同线程 → 同线程内的 +1 次数 = 该 item 的精确 HTTP attempt 数
    # (旧"进程内取差"在并发下 item 间串号, 只是 upper bound)。
    _attempts = {"n": 0}
    _attempt_lock = threading.Lock()
    _tls_local = threading.local()

    def _tls_reset():
        _tls_local.n = 0

    # 流式 (可选): 必须在 attempt 计数层**之下**安装 → 计数包最外层, 每次 HTTP 尝试仍 +1。
    if a.stream:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import qwen_stream_patch  # noqa: E402
        qwen_stream_patch.install(qwen_backend, enabled=True)

    # 截断捕获: 装在计数层之前 (即最内圈, 紧贴底层非流式 HTTP), 记录每响应 finish_reason。
    import trunc_capture_patch  # noqa: E402
    trunc_capture_patch.install(qwen_backend)

    # thinking-off: 必须装在 stream patch **之后** (计数层之下) —— stream patch 的流式分支直接调
    # _stream_post, 不经过内层 _post_chat_completion, 装在内圈会丢失字段 (GLM 实际走流式)。
    # 仅当 --thinking-off 时安装 → 默认对 Pro 零影响; GLM 显式开启以关闭服务端思考。
    _thinking_runtime = "server_default"
    if a.thinking_off:
        import glm_thinking_off_patch  # noqa: E402
        glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
        _thinking_runtime = {"chat_template_kwargs": {"enable_thinking": False}}

    _orig_post = qwen_backend._post_chat_completion

    def _post_counted(payload, timeout, config):
        with _attempt_lock:
            _attempts["n"] += 1
        _tls_local.n = getattr(_tls_local, "n", 0) + 1
        # 目标侧调用强制 stream=True (纯传输层; 不触碰模型/解码/温度/thinking)
        if a.stream:
            payload = dict(payload, stream=True)
        return _orig_post(payload, timeout, config)

    qwen_backend._post_chat_completion = _post_counted

    cfg = qwen_backend.TARGET_CONFIG
    token_key = "max_completion_tokens" if cfg.use_max_completion_tokens else "max_tokens"
    serialized = {
        "model": cfg.deployment,
        "base_url": cfg.base_url,
        token_key: min(a.max_tokens, cfg.max_tokens),
        "stream": bool(a.stream),
        "temperature": cfg.temperature,
        "thinking": ({"chat_template_kwargs": {"enable_thinking": True}} if cfg.enable_thinking
                     else _thinking_runtime),
    }
    if serialized["model"] != a.model:
        print(f"[rq3a] BLOCKED: 生效 model={serialized['model']} ≠ 请求 {a.model}", file=sys.stderr)
        return 2

    # 续跑: --only-ids 只重算指定题, 结果 merge 进已有 cache (其余题不发请求)。
    all_train = ev.load_split(SPLIT_DIR, "train", truncate=True)[: a.train_n]
    only = {s.strip() for s in (a.only_ids or "").split(",") if s.strip()}
    train_items = [it for it in all_train if str(it["id"]) in only] if only else all_train
    s0 = open(S0_PATH, encoding="utf-8").read()
    os.makedirs(a.out_dir, exist_ok=True)
    cache_path = os.path.join(a.out_dir, "train_s0_cache.json")
    log_path = os.path.join(a.out_dir, "calls_s0.jsonl")

    print(f"[rq3a] model={a.model} train_n={len(train_items)} rpm={a.rpm} burst={a.burst} workers={a.workers}")
    print(f"[rq3a] serialized: {json.dumps(serialized, ensure_ascii=False)}")
    print(f"[rq3a] out: {a.out_dir}")
    if a.dry_run:
        print("[rq3a] dry-run: 0 请求")
        return 0

    def _one(it):
        t0 = time.time()
        _tls_reset()
        trunc_capture_patch.reset()
        r = ev.run_one(it, s0, "rq3a_s0")
        cap = trunc_capture_patch.last()
        exact_attempts = getattr(_tls_local, "n", 0)
        # 逐题 token 记账: 用 thread-local totals() (本 item 全部 attempt 之和), 替代进程级
        # get_token_summary() —— 后者在并发下串号 (如 completion_tokens=32768=2×16384)。
        usage = trunc_capture_patch.totals()
        # 截断分类 (流式): run_one 不存 response/finish, 此处据最内圈捕获的 finish_reason +
        # token 总量推断。疑似截断的题**不得**默默当 agent_ok=True 失败入池, 须人工裁定。
        fr = cap.get("finish_reason")
        cap_usage = cap.get("usage") or {}
        ct = cap_usage.get("completion_tokens")
        max_tok = serialized[token_key]
        suspected_trunc = bool(fr == "length" or (ct is not None and ct >= max_tok))
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "stage": "rq3a_s0",
            "item_id": str(it["id"]),
            "model": serialized["model"],
            "thinking": serialized["thinking"],
            token_key: serialized[token_key],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.time() - t0, 2),
            # 实测截断证据 (最内圈单响应; token 字段近似模式不采信外, finish_reason 可信)
            "finish_reason": fr,
            "resp_completion_tokens": ct,
            # thinking-off 核实: 最内圈流式响应累计的 reasoning 字符数 (注在 message 里)。
            # 非流式路径无此字段 → None。思考开启时通常 数十 k; 关闭时应≈0 或无该字段。
            "reasoning_chars": (cap.get("reasoning_chars")),
            # 真 attempt 数 (2026-12-04 修正): 用 _BUDGET_HOOK 精确计, 非进程内取差 (并发串号)。
            "attempts": exact_attempts,
            "hard": int(r["hard"]),
            "pass_rate": r["pass_rate"],
            "agent_ok": r.get("agent_ok"),
            "suspected_truncation": suspected_trunc,
        }
        with _log_lock:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return r, suspected_trunc

    cache, errs, n = {}, [], 0
    trunc_ids: list[str] = []
    if only and os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
        print(f"[rq3a] merge bases: 盘上已有 {len(cache)} 题", flush=True)
    # 复用: `--seed-cache` 显式 seed 文件 (agent_ok=True 合法题);
    # 否则 **默认从已有 cache_path 复用** 合法题 (agent_ok=True) — resume 时缺题只重算缺失/infra 题,
    # 不重烧已评过的合法题 (用户 2026-12-04 指令 "不重复生成合格缓存")。
    _seed_src = a.seed_cache if (a.seed_cache and os.path.exists(a.seed_cache)) else \
        (cache_path if os.path.exists(cache_path) else "")
    if _seed_src:
        seeded = json.load(open(_seed_src, encoding="utf-8"))
        if isinstance(seeded, list):
            seeded = {str(r["id"]): r for r in seeded}
        _want = {str(it["id"]) for it in train_items}
        _added = 0
        for k, r in seeded.items():
            if k in _want and k not in cache and r.get("agent_ok") is True \
                    and isinstance(r.get("pass_rate"), (int, float)) \
                    and r.get("pass_rate") >= 0 and not r.get("suspected_truncation"):
                cache[k] = r
                _added += 1
        print(f"[rq3a] 复用 {_added} 题合法结果 (src={_seed_src}), 待评 "
              f"{len([it for it in train_items if str(it['id']) not in cache])} 题", flush=True)
    _todo = [it for it in train_items if str(it["id"]) not in cache]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_one, it): str(it["id"]) for it in _todo}
        for fut in as_completed(futs):
            n += 1
            try:
                r, suspected_trunc = fut.result()
                cache[str(r["id"])] = r
                if suspected_trunc:
                    trunc_ids.append(str(r["id"]))
            except Exception as e:  # noqa: BLE001
                errs.append({"id": futs[fut], "err": repr(e)[:300]})
            # 每题落盘 (2026-11-30 #27): 外层 wall-clock timeout 可能在最后一题上 SIGTERM,
            # 原先只在全部结束后写 cache → 超时即全丢。逐题原子写保证可续跑。
            # (2026-12-04: 去 `if only` 条件 — 全量跑同样逐题落盘 → resume 时可 --seed-cache 复用)
            _tmp = cache_path + ".tmp"
            with open(_tmp, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
            os.replace(_tmp, cache_path)
            if n % 10 == 0:
                print(f"[rq3a] {n}/{len(train_items)} done", flush=True)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    hard_n = sum(int(r["hard"]) for r in cache.values())
    fail_ids = sorted(int(k) for k, r in cache.items() if int(r["hard"]) == 0)
    infra_fail = sorted(k for k, r in cache.items() if not r.get("agent_ok"))
    summary = {
        "model": a.model,
        "serialized_request": serialized,
        "rpm": a.rpm, "burst": a.burst,
        "split_dir": SPLIT_DIR, "train_n": len(train_items),
        "n_result": len(cache), "hard_pass": hard_n, "fail_pool": len(cache) - hard_n,
        "fail_ids": fail_ids,
        "infra_fail_ids": infra_fail,  # agent_ok=False: 5 次重发后仍失败, 需重试或剔除
        # 疑似 cap 截断 (finish=length 或 completion>=max_tokens): 非"合法解错", 不计入合法失败池,
        # 须人工裁定 (更小 cap 重跑 / 检查网关 content 截断) — 见 docs/phase2_issues_202612.md。
        "suspected_truncation_ids": sorted(set(trunc_ids)),
        "truncation_evidence_note": "call_log 行含 finish_reason/resp_completion_tokens/suspected_truncation",
        "only_ids": sorted(only),
        "errors": errs,
        "cache_path": cache_path, "call_log": log_path,
        "attempts_http": _attempts["n"],
        "tracker": qwen_backend.get_token_summary().get("rq3a_s0", {}),
    }
    with open(os.path.join(a.out_dir, "s0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("fail_ids", "suspected_truncation_ids")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
