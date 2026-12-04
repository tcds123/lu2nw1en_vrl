#!/usr/bin/env python3
"""P0 · 跨模型 (Pro/GLM) S₀ 全量评测 runner — evaluator v2 版 (需预算批准后才 --run)。

与 `p0_val395_s0_runner_v2.py` (Flash Val394 冻结基线) 的区别: **只把调度层参数化**, 评测契约一字不改:
  * split / split-dir / model / out-root 走参数; train785 与 val394 共用同一判分/持久化/预算逻辑。
  * 判分仍走 `appsplus_eval_v2.evaluate_v2` (冻结 sha 6c3e5744, 与 Flash Val394 同版);
    stdin 题 3 次多数、fncall 单次、v1 对照字段 hard_v1 照旧 (#157 契约 v3)。
  * 逐题持久化 response / extracted_code / v2 明细 / usage / n_calls; 断点续跑。
  * 预算守卫 + infra 暂停 + 非 --run 路径全局禁网, 全部沿用 Flash runner 的机制。

数据口径 (见 docs/xmodel_unified_protocol_20261202.md):
  * train785 = full seed42 train 790 − 坏题 {1333,5199,5743,6090,7413} (契约 oracle 不能全过)。
  * val394  = full val 395 − 坏题 {3011}。
  * 复用 = 0: 旧 Pro/GLM s0 cache 只存 pass 摘要、无 response, 不可离线复用 → 全部 live。

用法 (预算批准后):
  python scripts/p0_xmodel_s0_runner_v2.py --check --model deepseek-v4-pro --split train
  python scripts/p0_xmodel_s0_runner_v2.py --run  --model deepseek-v4-pro --split train \
      --budget-proposal outputs/rq3/xmodel_pro/s0_train785_budget.json
  python scripts/p0_xmodel_s0_runner_v2.py --finalize <run_dir>
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT = "/data/zhuldz/lunwen"
HERE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE
            and not os.path.abspath(p or ".").startswith(os.path.join(HERE, "code"))]
sys.path = [p for p in sys.path if p]
sys.path.insert(0, os.path.join(HERE, "code"))
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, HERE)

import yaml  # noqa: E402

# --- 模型登记表: 仅路由/密钥差异, 评测口径 (run_one/_build_*/max_tokens/temperature) 完全一致 ---
MODELS = {
    "deepseek-v4-flash": {"base_url": "https://aimpapi.midea.com/t-aigc/llm-openai-api",
                          "aigc_user": "", "thinking": "false"},
    "deepseek-v4-pro":   {"base_url": "https://aimpapi.midea.com/t-aigc/llm-openai-api",
                          "aigc_user": "", "thinking": "server_default", "deployment": "deepseek-v4-pro"},
    "glm-5.2":           {"base_url": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1",
                          "aigc_user": "midea", "thinking": "server_default", "deployment": "glm-5.2"},
}

# full seed42 split 根 (train/val/test 三个 items.json 都在这里)
FULL_SPLIT_DIR = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
                  "appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42")
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"

# 坏题 (契约 oracle: n_pairs>0 且 oracle_pass_guarded<n_pairs → 题本身坏, 非模型失败; 不进分母)
BAD_IDS = {
    "train": {"1333", "5199", "5743", "6090", "7413"},   # 785 = 790 − 5
    "val":   {"3011"},                                    # 394 = 395 − 1
}
CHUNK = 25
# infra pause 阈值: 0.05 → 0.15。thinking 端点 (Pro/GLM) 在 APPS-Plus 难题上 infra 率
# 长期稳定 ~8% (Pro) 甚至更高 (GLM), 属端点固有长尾 (超长思考 >timeout 转不可判), 非故障。
# 5% 阈值使每块完成即 PAUSE → 反复重启浪费进度。15% 仍能捕获真故障 (鉴权/端点挂/网络全断)
# 但容忍思考端点固有 infra。infra 本身不入失败池, 不影响 pass rate 正确性。
INFRA_PAUSE_RATIO = 0.15

CHAT_RETRIES = 5  # chat_target 内每 attempt 一次 read timeout; 与 run_one retries=5 对齐
# 跨运行硬预算 (#20): --run 必须给 --budget-cap (>0) 或已批准 --budget-proposal。
from p0_budget_guard import BudgetGuard, BudgetExceeded  # noqa: E402
BUDGET = None
API_ALLOWED = False

import skillopt  # noqa: E402
if not os.path.abspath(skillopt.__file__).startswith("/data/zhuldz/skillopt/skillopt/"):
    raise SystemExit(f"skillopt resolved to {skillopt.__file__}, expected upstream")
import tf_skill_optimizer_appsplus as T  # noqa: E402
import appsplus_eval_v2 as V2  # noqa: E402
from tf_skill_optimizer_appsplus import appsplus_evaluate as _appsplus_evaluate  # noqa: E402
from skillopt.model import qwen_backend as _QB  # noqa: E402
from skillopt.model.qwen_backend import TARGET_CONFIG  # noqa: E402

assert os.path.abspath(T.__file__) == os.path.join(HERE, "tf_skill_optimizer_appsplus.py"), T.__file__
assert hasattr(T, "_evaluate_d5") and hasattr(T, "_build_system") and hasattr(T, "_build_user")

SKILLOPT_EVAL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/evaluator.py"
EXPECTED_SHA = {
    "appsplus_eval_v2.py":
        "6c3e57449e07088969458dad09dc0993a97fa471e42d2866d9e5c9f1b99b1650",
    "appsplus_contract_oracle.py":
        "6f738b245edab83b119ee2af6f63c9d7b8ec73b59c5f942f3c5225fe04a2d38a",
    "skillopt_evaluator":
        "b01ddbf6968971157ce9d306a1d884fac9b22bde4e4de4c72bec9f4b42a6b6b5",
}

CFG = {}  # 运行期全局: split/model/out_root/stage/budget_ledger


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_split_items(split):
    p = os.path.join(FULL_SPLIT_DIR, split, "items.json")
    d = json.load(open(p, encoding="utf-8"))
    return d, p


def _runtime_test_code(item):
    # 与生产 run_one 一致: 不 truncate, 保留原始顺序 (truncate 会按 pair 字节重排 → stdin 错位)。
    tc = item["test_code"]
    return tc if isinstance(tc, str) else json.dumps(tc)


def evaluate(item, response):
    tc = _runtime_test_code(item)
    q = str(item.get("question", ""))
    if V2.route_fast(tc, q, "") == "stdin":
        evs = [V2.evaluate_v2(response, tc, q, starter_code="", truncate=False) for _ in range(3)]
        hard = 1 if sum(int(e["hard"]) for e in evs) >= 2 else 0
        ev = next(e for e in evs if e["hard"] == hard)
        try:
            hard_v1 = _appsplus_evaluate(response, tc)["hard"]
        except Exception as _e:  # noqa: BLE001
            hard_v1 = "exc:%s: %s" % (type(_e).__name__, str(_e)[:160])
    else:
        ev = V2.evaluate_v2(response, tc, q, starter_code="", truncate=False)
        hard = ev["hard"]
        try:
            hard_v1 = T._evaluate_d5(response, tc, q)["hard"]
        except Exception as _e:  # noqa: BLE001
            hard_v1 = "exc:%s: %s" % (type(_e).__name__, str(_e)[:160])
    return {"hard": hard, "soft": ev["soft"], "pass_rate": ev["pass_rate"],
            "fail_reason": (ev.get("fail_reason") or "")[:1000],
            "error_type": ev.get("error_type"), "route": ev.get("route"),
            "route_evidence": ev.get("route_evidence"), "entry": ev.get("entry"),
            "hard_v1": hard_v1, "code": ev.get("code"), "hard_v2_single": ev["hard"]}


class InfraPause(Exception):
    pass


def run_one(item, skill_content, run_dir, reused=None, pause=None, counter=None, claimed=None):
    qid = str(item["id"])
    out = {"id": qid, "difficulty": item.get("difficulty", "?"), "hard": 0, "soft": 0.0,
           "pass_rate": [-3.0], "agent_ok": False, "fail_reason": "", "response": None,
           "extracted_code": None, "finish_reason": None, "latency_s": None,
           "source": "live" if reused is None else "reuse",
           "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "n_calls": 0}
    rp = os.path.join(run_dir, "responses", qid + ".json")
    if os.path.exists(rp):
        try:
            prev = json.load(open(rp, encoding="utf-8"))
            if (prev.get("agent_ok") and prev.get("response")
                    and prev.get("hard_v1") is not None):
                return {k: prev.get(k) for k in out}
        except Exception:  # noqa: BLE001
            pass
    if pause is not None and pause["paused"]:
        raise InfraPause(qid)
    t0 = time.time()
    # 局部异常/成功都先落盘真实 response, 再评测 — 评测崩溃不再丢已付代价的生成。
    # 成功时 response 持久化后 resume 可离线重评 (无需重发), response 为空 => agent_ok 必 False。
    response = None
    try:
        if reused is not None:
            response = reused["response"]
        else:
            if not API_ALLOWED:
                raise RuntimeError("API 被全局守卫禁止 (非 --run 路径); 拒绝发请求")
            # 预算扣账统一由 _BUDGET_HOOK 在每次真实 HTTP attempt 前完成 (含重试);
            # 此处不再按题 reserve, 避免双计与"重试不计"口径偏差 (授权硬约束: 37100 含重试)。
            system = T._build_system(skill_content)
            user = T._build_user(item)
            # timeout=300: 实测 thinking 端点超长题 (单次 >300s) 占少数, 300s 快速失败转 infra
            # (不可判, 不入失败池) 让 workers 快速回填 > 600s 让慢题完成 (后者全批阻塞吞吐归零)。
            # retries=5: 瞬时抖动在重试内恢复; 持续 >300s 的题 5 次后转 infra。
            response, usage = _QB.chat_target(system=system, user=user,
                                              max_completion_tokens=CFG.get("max_tokens", 16384),
                                              retries=5, stage=CFG["stage"], timeout=CFG.get("timeout", 300))
            u = usage or {}
            out["n_calls"] = int(u.get("n_calls", 1) or 1)
            out["usage"] = {k: int(u.get(k, 0) or 0) for k in ("prompt_tokens", "completion_tokens")}
            out["response"] = response
            out["latency_s"] = round(time.time() - t0, 2)
            atomic_json(rp, out)   # 先存 response, 再评测
        ev = evaluate(item, response)
        # 思考撞顶截断检测 (#165): completion==max_tokens 时回答可能被思考挤掉 → 越界 (空提取/-1),
        # 不按真实失败入池, 转 infra (不可判, 不入失败池; 与原 16384 撞顶口径一致)。
        _u = out.get("usage") or {}
        if _u.get("completion_tokens", 0) >= CFG.get("max_tokens", 16384):
            raise RuntimeError(f"truncated: completion_tokens={_u.get('completion_tokens')} "
                               f">= max_tokens={CFG.get('max_tokens')}")
        out.update(ev)
        out.update({"agent_ok": True, "response": response,
                    "extracted_code": ev.get("code")})
    except InfraPause:
        raise
    except BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001  生成本身异常 → infra, 不进失败池
        out["fail_reason"] = (f"infra: {e!r}")[:500]
    out["latency_s"] = round(time.time() - t0, 2)
    # watchdog 已判该题超时并落 infra → 卡死 worker 迟到的结果丢弃, 不覆写 infra 记录 (#167)。
    if claimed is not None and claimed.get(qid) is False:
        return {"id": qid, "agent_ok": False, "latency_s": out["latency_s"]}
    atomic_json(rp, out)
    return {k: v for k, v in out.items() if k not in ("response", "extracted_code")}


def verify_manifest(split, items_path):
    got = {
        "appsplus_eval_v2.py": sha(os.path.join(HERE, "appsplus_eval_v2.py")),
        "appsplus_contract_oracle.py": sha(os.path.join(HERE, "appsplus_contract_oracle.py")),
        "skillopt_evaluator": sha(SKILLOPT_EVAL),
    }
    diffs = {k: (EXPECTED_SHA[k], got[k]) for k in EXPECTED_SHA if EXPECTED_SHA[k] != got[k]}
    return {"sha_ok": not diffs, "sha_diffs": diffs, "sha_actual": got,
            "split": split, "items_path": items_path,
            "bad_ids": sorted(BAD_IDS[split]),
            "model": {"deployment": TARGET_CONFIG.deployment, "base_url": TARGET_CONFIG.base_url,
                      "temperature": TARGET_CONFIG.temperature,
                      "enable_thinking": bool(TARGET_CONFIG.enable_thinking),
                      "max_completion_tokens": CFG.get("max_tokens", 16384)},
            "s0_skill_sha": sha(S0_SKILL),
            "evaluator": "appsplus_eval_v2.evaluate_v2 (reuse=0, all live)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--finalize", metavar="RUN_DIR")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--split-dir", default="", help="覆盖 full split 根 (默认 FULL_SPLIT_DIR)")
    ap.add_argument("--out-root", default="", help="覆盖 run 根 (默认 outputs/rq3/p0_xmodel_<model>)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="单请求 max_completion_tokens (含思考+回答); GLM 思考占预算, 8192 会大量撞顶, 默认 16384")
    ap.add_argument("--timeout", type=int, default=300,
                    help="单次 HTTP read timeout 秒 (GLM 封顶后单题可 ~120s; 300 留余量)")
    ap.add_argument("--route-serial", action="store_true",
                    help="单路串行调度 (GLM 多路并行实测整批阻塞; 串行可稳定完成)")
    ap.add_argument("--think-cap", type=int, default=0,
                    help="额外封顶 config.max_tokens (>0 时取 min); 0=不封顶")
    ap.add_argument("--rpm", type=int, default=0,
                    help="QWEN_CHAT_MAX_RPM 覆盖 (>0 设进程级 token bucket); 默认沿用 env/28")
    ap.add_argument("--resume-dir", default="",
                    help="复用既有 run_dir 的 responses/ 续跑 (只补未完成题; run_one 自动跳过 agent_ok 题)")
    ap.add_argument("--budget-cap", type=int, default=0,
                    help="软预算预警阈值 (达阈值仅告警+记录, 不阻断; 2026-12-03 起不再作硬停)")
    ap.add_argument("--hard-cap", type=int, default=0,
                    help="整轮真实硬边界 (账本行数>=此值才硬停; 0=无硬边界, 仅软告警)")
    ap.add_argument("--share-budget", action="store_true",
                    help="val 复用 train 账本 (S₀ 每模型 1296 覆盖 train+val 合并口径)")
    ap.add_argument("--budget-proposal", metavar="JSON")
    ap.add_argument("--reprobe-infra", action="store_true",
                    help="resume 时把低于 STALE_INFRA_AGE_S 的 infra(response 空)记录视为作废、重新评测入池")
    args = ap.parse_args()

    if args.finalize:
        CFG.update(split=args.split)
        return finalize(args.finalize, args.split)

    global FULL_SPLIT_DIR, API_ALLOWED, BUDGET
    if args.split_dir:
        FULL_SPLIT_DIR = args.split_dir
    model = args.model
    reg = MODELS[model]
    safe = model.replace(".", "_").replace("-", "_")
    out_root = args.out_root or os.path.join(ROOT, "outputs/rq3", f"p0_xmodel_{safe}")
    stage = f"p0_xmodel_{safe}_{args.split}_s0"
    # --share-budget: val 复用 train 的账本/stage, 使 train785+val394 续记同一真实账本 (连续可审计)。
    # 2026-12-03 策略: 该账本 cap 仅为软预警, val 不再受"单模型累计次数"阻断。
    if args.share_budget:
        stage = f"p0_xmodel_{safe}_train_s0"
    ledger = os.path.join(out_root, "_budget", stage + ".jsonl")
    CFG.update(split=args.split, model=model, out_root=out_root, stage=stage)

    # 注入路由/密钥 (仅本进程; 不打印/不落盘)。thinking 标记仅作记录, 实际由端点默认决定。
    prov = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"),
                               encoding="utf-8"))["providers"][model]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = reg["base_url"]
    os.environ["QWEN_CHAT_MODEL"] = reg["deployment"]
    if reg["aigc_user"]:
        os.environ["AIGC_USER"] = reg["aigc_user"]
        os.environ["QWEN_CHAT_AIGC_USER"] = reg["aigc_user"]
    if args.rpm > 0:
        # 进程级 token bucket (lazily init at first chat_target) — 必须在任何调用前设。
        os.environ["QWEN_CHAT_MAX_RPM"] = str(args.rpm)
    # ⚠ TARGET_CONFIG/OPTIMIZER_CONFIG 在 import 时由 env 计算 (qwen_backend L114-115),
    # 此刻 env 还是空 → 必须显式写回 config.api_key/base_url, 否则 _post_chat_completion
    # 读到空 api_key → 不发 Authorization 头 → HTTP 401/403 (2026-12-02 Phase A 实测根因)。
    for _cfg in (TARGET_CONFIG, _QB.TARGET_CONFIG, _QB.OPTIMIZER_CONFIG):
        _cfg.api_key = prov["api_key"]
        _cfg.base_url = reg["base_url"]
        _cfg.deployment = reg["deployment"]   # 否则 frozen 默认 'Qwen/Qwen3.5-4B' → HTTP 400 不支持的模型
    if args.think_cap > 0:
        for _cfg in (TARGET_CONFIG, _QB.TARGET_CONFIG):
            if getattr(_cfg, "max_tokens", None):
                _cfg.max_tokens = min(_cfg.max_tokens, args.think_cap)
    CFG["max_tokens"] = args.max_tokens

    items, items_path = load_split_items(args.split)
    API_ALLOWED = bool(args.run)
    if args.run:
        cap = args.budget_cap
        if args.budget_proposal:
            pj = json.load(open(args.budget_proposal, encoding="utf-8"))
            if pj.get("status") != "APPROVED":
                raise SystemExit(f"预算提案未批准: {args.budget_proposal} status={pj.get('status')}")
            cap = int(pj["cap"])
        if cap <= 0 and args.hard_cap <= 0:
            # 2026-12-03 策略: 允许只给软预算或只给整轮硬边界之一; 两者都 0 才拒绝。
            raise SystemExit("--run 需给出 --budget-cap>0 (软预警) 或 --hard-cap>0 (整轮硬边界)"
                             " 或 --budget-proposal")
        BUDGET = BudgetGuard(ledger=ledger, cap=cap, stage=stage, proposal=args.budget_proposal,
                             hard_cap=args.hard_cap)
        # 注册 per-attempt 预算钩子: chat_target 每次真实 HTTP attempt (含重试) 前调用,
        # 使账本 == 真实请求数, 满足授权"37100 实际请求含重试"的硬约束。
        # slot 用分片级别 (stage), 具体 qid 已随 responses 落盘。
        _QB.set_budget_hook(lambda st, role, attempt: BUDGET.reserve(
            slot=f"{st}:{CFG['split']}", attempt=attempt, note=role))
        # 并发节流: 后端 _get_rate_limiter() 的默认桶是硬编码 30rpm (属 DeepSeek-V3.2 时代,
        # Pro/GLM thinking 端点实测 30rpm 即打满共享网关致断连)。必须在发请求前装好自定义限速器,
        # 否则 --rpm 不生效 → 不受控并发打满网关 + 无请求落地 (Issue #164)。
        if args.rpm > 0:
            _QB._rate_limiter = _QB._TokenBucket(rate_per_sec=args.rpm / 60.0, capacity=min(args.rpm, 5))
            print(f"[throttle] rate limiter rpm={args.rpm} installed", flush=True)
        if args.timeout > 0:
            CFG["timeout"] = args.timeout
        # 思考预算封顶 (Issue #165): GLM 服务端默认思考, 不封顶则单题思考可无限 >300s → 5 次全 300s 超时
        # → 全军 infra, done 永 0 (实测 GLM 无并发最小请求 120s 仍超时, 缩 max_token 才回)。
        # 封顶统一在 _cfg 写回块完成 (TARGET_CONFIG/_QB.TARGET_CONFIG).
        print(f"[think] target max_tokens={getattr(TARGET_CONFIG, 'max_tokens', None)} "
              f"(per-request max_completion_tokens={args.max_tokens})", flush=True)
        _hc = args.hard_cap if args.hard_cap > 0 else "none"
        print(f"[budget] soft_cap={cap} hard_cap={_hc} ledger={ledger} used={BUDGET.used()} "
              f"(软预警不阻断) hook=on", flush=True)

    vm = verify_manifest(args.split, items_path)
    print(json.dumps(vm, ensure_ascii=False, indent=1))
    if not vm["sha_ok"]:
        raise SystemExit("MANIFEST SHA MISMATCH — 拒绝启动")

    bad = BAD_IDS[args.split]
    todo = [it for it in items if str(it["id"]) not in bad]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[plan] split={args.split} model={model} valid={len(todo)} reuse=0 live={len(todo)} "
          f"bad_excluded={sorted(bad)}", flush=True)
    if not args.run:
        print("[check] 校验通过; 未发请求")
        return

    if args.resume_dir:
        # 复用既有 run_dir: 直接在其 responses/ 续跑 (run_one 自动跳过 agent_ok 题)。
        # 注意: 该目录须属于同一 split/model/stage, 调用方负责保证。
        run_dir = args.resume_dir
        if not os.path.isdir(os.path.join(run_dir, "responses")):
            raise SystemExit(f"--resume-dir 无 responses/: {run_dir}")
        n_done = len([f for f in os.listdir(os.path.join(run_dir, "responses")) if f.endswith(".json")])
        # 关键: 从 todo 中剔除已 agent_ok 题 → 28 workers 直接铺满未完成题,
        # 不被已落盘的秒回题占位/被旧 chunk 顺序拖尾 (否则 chunk0 的 infra 重试拖住 chunk1+)。
        _rdir = os.path.join(run_dir, "responses")
        # --reprobe-infra: 旧构建 infra 题不存 response, resume 永不重试 → 单调丢题, 无法补入池。
        # 开启后, response 为空且 latency_s < STALE_INFRA_AGE_S 的 infra 记录视为作废:
        # 移到 stale/ 归档 (不删既有产物) 并从 todo 保留 → 本次以新 timeout/代码重评入池。
        STALE_INFRA_AGE_S = 600
        _stale_dir = os.path.join(run_dir, "stale")
        n_stale = 0
        if args.reprobe_infra:
            os.makedirs(_stale_dir, exist_ok=True)
            for _fn in os.listdir(_rdir):
                if not _fn.endswith(".json"):
                    continue
                try:
                    _r = json.load(open(os.path.join(_rdir, _fn), encoding="utf-8"))
                    _lat = _r.get("latency_s") or 0
                    # 仅作废"快速失败型" infra (注意: run_one 的 latency_s 只含成功路径,
                    # infra 路径落 NULL → 用显式 None 判定快速失败近似为 0, 慢超时保留)
                    if (not _r.get("agent_ok")) and not _r.get("response") and (_lat or 0) < STALE_INFRA_AGE_S:
                        os.replace(os.path.join(_rdir, _fn), os.path.join(_stale_dir, _fn))
                        n_stale += 1
                except Exception:  # noqa: BLE001
                    pass
        done_ok = set()
        for _fn in os.listdir(_rdir):
            if not _fn.endswith(".json"):
                continue
            try:
                _r = json.load(open(os.path.join(_rdir, _fn), encoding="utf-8"))
                if _r.get("agent_ok") and _r.get("response") and _r.get("hard_v1") is not None:
                    done_ok.add(str(_r["id"]))
            except Exception:  # noqa: BLE001
                pass
        before = len(todo)
        todo = [it for it in todo if str(it["id"]) not in done_ok]
        print(f"[resume] run_dir={run_dir} 已有 {n_done} 题 response; agent_ok 复用 {len(done_ok)}; "
              f"作废重评 {n_stale}; 待跑 {len(todo)}/{before} (infra/未完成题重试)", flush=True)
    else:
        run_dir = os.path.join(out_root, f"run_{args.split}_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    for sub in ("chunks", "responses"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    proto = dict(vm)
    proto.update({"stage": stage, "run_dir": run_dir, "n_valid": len(todo), "n_live": len(todo),
                  "bad_excluded": sorted(bad),
                  "item_ids_sha256": hashlib.sha256(
                      ",".join(str(it["id"]) for it in items).encode()).hexdigest(),
                  "budget_ledger": ledger,
                  "persist": "response/extracted_code/v2(hard/soft/pass_rate/fail_reason/error_type/route)/"
                             "usage(prompt+completion)/n_calls/hard_v1",
                  "infra_pause_ratio": INFRA_PAUSE_RATIO})
    atomic_json(os.path.join(run_dir, "protocol.json"), proto)
    print(f"run_dir={run_dir}", flush=True)
    skill_content = open(S0_SKILL, encoding="utf-8").read()

    pause = {"paused": False, "reason": None}
    lock = threading.Lock()
    counts = {"done": 0, "infra": 0}
    # 心跳/看门狗: chunk 模式 with 块同步, 单块慢题收尾可长时间阻塞 (间歇间隔被静默)。
    hb = {"last": time.time()}

    def _watchdog():
        while not pause["paused"]:
            time.sleep(60)
            with lock:
                idle = time.time() - hb["last"]
                done, infra = counts["done"], counts["infra"]
            print(f"[hb] done={done} infra={infra} 自上次完成 {idle:.0f}s", flush=True)

    threading.Thread(target=_watchdog, daemon=True).start()

    # 单请求收尾超时: chat_target 内部 read timeout=300 只在“无字节”时触发; GLM 思考若持续缓慢吐字节,
    # 单个 future 可远超 300s 而不触发 (实测 N=8 并行 290s 零返回, 单请求却 ~150s 完成)。超过
    # item_deadline 即标 infra (不可判, 不入失败池) 并释放 worker, 保证池持续转动。
    # deadline 覆盖 chat_target 内部最坏路径: retries × timeout (每 attempt 自带 read timeout) + 重试退避余量。
    # 旧值 timeout+120 会在慢题第 1 次 attempt 未超时时误标 infra (#166)。
    item_deadline = CFG.get("timeout", 300) * CHAT_RETRIES + 120

    def do(it):
        try:
            r = run_one(it, skill_content, run_dir, None, pause, counts)
        except InfraPause:
            return None
        with lock:
            counts["done"] += 1
            hb["last"] = time.time()
            if not r.get("agent_ok"):
                counts["infra"] += 1
                ratio = counts["infra"] / max(counts["done"], 1)
                if counts["done"] >= 20 and ratio > INFRA_PAUSE_RATIO and not pause["paused"]:
                    pause["paused"] = True
                    pause["reason"] = f"infra {counts['infra']}/{counts['done']}={ratio:.1%}"
                    print(f"[PAUSE] {pause['reason']}", flush=True)
        return r

    # 速度路由 (#165): 用户指定 --route-serial 时, 在单线程内按顺序逐题发 (实测 GLM 多路并行会令每条
    # 请求无限阻塞, 单路串行每条约 ~150s 可完成)。路由为 worker 数=1 的同一调度器, 与并行分支预算/落盘口径一致。
    n_workers = 1 if args.route_serial else args.workers
    ex = ThreadPoolExecutor(max_workers=n_workers)
    remaining = list(todo)
    inflight = {}      # future -> (deadline, item_id)
    claimed = {}       # qid -> True; watchdog 判超时后置 False, 阻止卡死 worker 后续覆写 infra 记录
    halt = {}          # qid -> 已被 watchdog 落盘 infra (主循环不再计该题)
    cron_target = {"due": 0}  # 上次打印 progress 的 done 目标 → 每跨 25 触发一次

    def _finalize_infra(qid, why):
        atomic_json(os.path.join(run_dir, "responses", f"{qid}.json"),
                    {"id": qid, "agent_ok": False, "fail_reason": f"infra: {why}",
                     "latency_s": item_deadline})

    def _counts_infra():
        counts["infra"] += 1
        ratio = counts["infra"] / max(counts["done"], 1)
        if counts["done"] >= 20 and ratio > INFRA_PAUSE_RATIO and not pause["paused"]:
            pause["paused"] = True
            pause["reason"] = f"infra {counts['infra']}/{counts['done']}={ratio:.1%}"
            print(f"[PAUSE] {pause['reason']}", flush=True)

    main_hb = {"last_running": None}

    # 调度许可 (#167): ThreadPoolExecutor 无法取消正在运行(future)的线程, 卡死 worker 会永久占满池。
    # 因此用一个"独立于 future 存活"的许可数控制未完成题上限: 只在 worker 线程真正返回时归还,
    # 不因 watchdog 判 halt 而提前归还。卡死时 inflight 仍增长 (最多 n_workers 卡), 但 watchdog 逐题落
    # infra 后计数推进、主循环按"可发放许可"继续派活; 若全部卡死则池自然降速到卡死数, 由外层监控重启。
    permits = {"free": n_workers}  # 当前可新派 worker 数 (worker 线程返回时 +1)

    def _run_and_release(*a):
        try:
            return run_one(*a)
        finally:
            with lock:
                permits["free"] += 1

    def watcher():
        # 自包含看门狗 (#167): worker 卡在 urlopen read (无字节时才触发 timeout; 慢吐则永不触发)
        # 会永久占 future → inflight 不释放。watchdog 独立线程按 item_deadline 硬判超时,
        # 独立落 infra + 计指标 (与主循环对已完成 future 走 _finish), 主循环照常推进。
        # 卡死 worker 迟到的结果通过 claimed=False 丢弃, 不覆写 infra 记录。
        while not watcher_stop.is_set():
            time.sleep(3)
            try:
                now = time.time()
                for fut, (dl, it) in list(inflight.items()):
                    qid = str(it["id"])
                    if fut.done() or qid in halt:
                        continue
                    if now >= dl and claimed.get(qid) is not False:
                        claimed[qid] = False
                        halt[qid] = True
                        with lock:
                            counts["done"] += 1
                            _counts_infra()
                            hb["last"] = now
                        _finalize_infra(qid, f"item_deadline>{item_deadline}s")
                        print(f"[deadline] item {qid} 超 {item_deadline}s, 标 infra (watchdog)", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[watchdog] err {e!r}", flush=True)

    watcher_stop = threading.Event()
    threading.Thread(target=watcher, daemon=True, name="watchdog").start()

    def _finish(fut):
        deadline, it = inflight.pop(fut)
        try:
            r = fut.result()
        except InfraPause:
            return "infra_pause"
        except BudgetExceeded:
            return "budget"
        except Exception as e:  # noqa: BLE001
            r = None
            print(f"[warn] fut exc {e!r}", flush=True)
        failed = (r is None or not r.get("agent_ok"))
        with lock:
            # watchdog 可能已先判 halt 并落 infra → 该题已计入, 不重复
            if str(it["id"]) not in halt:
                counts["done"] += 1
                hb["last"] = time.time()
                if failed:
                    _counts_infra()
        # 喂断路器 (基于滑窗 infra 比例 + 冷却退避 + 半开探针)
        ctl["win"].append(1 if failed else 0)
        win = ctl["win"]
        if ctl["state"] in ("closed", "half"):
            if ctl["state"] == "half":
                if failed:
                    ctl["state"] = "open"
                    ctl["backoff"] = min(ctl["backoff"] * 2, 600.0)
                    ctl["cool_until"] = time.time() + ctl["backoff"] + random.uniform(0, 10)
                    print(f"[cb] 半开探针失败 → 继续冷却 {ctl['backoff']:.0f}s", flush=True)
                else:
                    ctl["consec_ok"] += 1
                    if ctl["consec_ok"] >= CB_HEAL_OKS:
                        ctl["state"] = "closed"
                        ctl["backoff"] = 30.0
                        ctl["max_inflight"] = n_workers
                        print(f"[cb] 连续 {CB_HEAL_OKS} 次成功 → 闭合, 并发回升 {n_workers}", flush=True)
            elif sum(win) >= CB_TRIP_FAILS and len(win) >= CB_FAIL_WINDOW:
                ctl["state"] = "open"
                ctl["max_inflight"] = max(1, ctl["max_inflight"] // 2)
                ctl["backoff"] = 30.0
                ctl["cool_until"] = time.time() + ctl["backoff"] + random.uniform(0, 10)
                print(f"[cb] 窗内 infra {sum(win)}/{len(win)} >= {CB_TRIP_FAILS} → 断开, 在途上限 "
                      f"{ctl['max_inflight']}, 冷却 {ctl['backoff']:.0f}s", flush=True)
        return None

    nch = (len(todo) + CHUNK - 1) // CHUNK
    submitted = 0
    finished = 0
    stop_reason = None
    # ── 自适应调度 (2026-12-03 策略): 断路器 + 指数退避 + 随机 jitter 探测 ──────────
    # 动态并发: worker 池固定 n_workers (ThreadPoolExecutor 不能缩), 用"在途上限"动态限流;
    # 失败突增时把在途上限砍到 1 (单探针), 成功连续 N 次再线性回升到 n_workers。优先用等待换稳定。
    CB_FAIL_WINDOW = 8          # 滑窗大小 (最近完成的 N 次结果)
    CB_TRIP_FAILS = 5           # 窗内 infra>=此数 → 断开 (砍并发+冷却)
    CB_HEAL_OKS = 5             # 冷却后连续成功 N 次 → 闭合 (回升并发)
    ctl = {"max_inflight": n_workers, "win": collections.deque(maxlen=CB_FAIL_WINDOW),
           "state": "closed", "consec_ok": 0, "cool_until": 0.0, "backoff": 30.0, "probes_done": 0}
    pend_base = 30.0
    while (inflight or remaining) and stop_reason is None:
        main_hb["last_running"] = time.time()
        now = time.time()
        # 断路器冷却: 不开新题, 到点后以单探针放行一道真实任务
        if ctl["state"] == "open":
            if now < ctl["cool_until"]:
                pass  # 等待冷却
            else:
                ctl["state"] = "half"          # 半开: 放 1 道探针
                ctl["consec_ok"] = 0
        eff_limit = 1 if ctl["state"] in ("open", "half") else ctl["max_inflight"]
        while (remaining and permits["free"] > 0 and not pause["paused"]
               and len(inflight) < eff_limit and now >= ctl["cool_until"]):
            it = remaining.pop(0)
            with lock:
                permits["free"] -= 1
            claimed[str(it["id"])] = True
            inflight_len = len(inflight)
            # 指数退避 + 随机 jitter: 刚恢复/半开时对每题加轻微随机等待, 避免同步冲击
            jitter = 0.0
            if ctl["state"] in ("half",) or inflight_len > 0:
                jitter = random.uniform(0, min(pend_base, 5.0 * (inflight_len + 1)))
                if jitter > 0:
                    time.sleep(jitter * 0.05)
            fut = ex.submit(_run_and_release, it, skill_content, run_dir, None, pause, counts, claimed)
            inflight[fut] = (time.time() + item_deadline, it)
            submitted += 1
            now = time.time()
        if pause["paused"] and not inflight:
            print(f"[stopped] {pause['reason']}; 断路器冷却中, 稍后续跑 (scheduler)", flush=True)
            pause["paused"] = False   # 交给断路器/调度器冷却恢复, 不退出、不询问
            pause["reason"] = None
            # 暂停时一律进冷却: 即便窗内尚未达触发数 (如 done<20 比例判据), 也切断/砍并发后探活恢复
            if ctl["state"] == "closed":
                ctl["state"] = "open"
                ctl["max_inflight"] = max(1, ctl["max_inflight"] // 2)
            ctl["cool_until"] = time.time() + ctl["backoff"] + random.uniform(0, 10)
            ctl["backoff"] = min(ctl["backoff"] * 2, 600.0)
        for fut in [f for f in list(inflight) if f.done()]:
            sr = _finish(fut)
            if sr == "budget":
                stop_reason = sr   # 仅真实整轮硬边界 (hard_cap) 触发; 软 cap 不会到这
                break
            # infra_pause 由 _finish 内部的 _counts_infra 置 pause["paused"];
            # 此处不再把它当退出信号 → 由上方 pause-reset + 断路器冷却/半开自动恢复。
        time.sleep(0.1)
        finished = counts["done"]
        if finished and finished % 25 == 0 and finished != cron_target["due"]:
            cron_target["due"] = finished
            print(f"progress done={counts['done']} infra={counts['infra']} submitted={submitted} "
                  f"inflight={len(inflight)}", flush=True)
    watcher_stop.set()
    ex.shutdown(wait=False, cancel_futures=True)
    print(f"[end] done={counts['done']} infra={counts['infra']} submitted={submitted} "
          f"pause={pause['paused']} reason={pause.get('reason')}", flush=True)
    print(f"run_dir={run_dir}")


def _pr_quantiles(valid):
    prs = sorted(r["pass_rate"] for r in valid
                 if isinstance(r.get("pass_rate"), (int, float)) and 0 < r["pass_rate"] < 1)
    if not prs:
        return {}
    import statistics
    return {"n_partial": len(prs), "mean": round(statistics.mean(prs), 3),
            "median": prs[len(prs) // 2]}


def finalize(run_dir, split):
    rdir = os.path.join(run_dir, "responses")
    recs = [json.load(open(os.path.join(rdir, fn), encoding="utf-8")) for fn in sorted(os.listdir(rdir))]
    bad = BAD_IDS[split]
    ok = [r for r in recs if r.get("agent_ok")]
    valid = [r for r in ok if r["id"] not in bad]
    infra = [r["id"] for r in recs if not r.get("agent_ok")]
    n_pass = sum(1 for r in valid if r["hard"] == 1)
    n_pass_v1 = sum(1 for r in valid if r.get("hard_v1") == 1)
    err, err_by_route = {}, {}
    for r in valid:
        base = r.get("error_type") or ("pass" if r["hard"] == 1 else "fail_no_type")
        k = base if r["hard"] == 1 else f"{base}({r.get('route')})"
        err[k] = err.get(k, 0) + 1
        err_by_route.setdefault(r.get("route"), {}).setdefault(base, 0)
        err_by_route[r.get("route")][base] += 1

    def _last_pr(r):
        pr = r.get("pass_rate")
        return pr[-1] if isinstance(pr, list) and pr else (pr if isinstance(pr, (int, float)) else 0)
    tok = {"prompt": sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in recs),
           "completion": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in recs),
           "calls": sum(int(r.get("n_calls", 0) or 0) for r in recs)}
    tok["total"] = tok["prompt"] + tok["completion"]
    summary = {
        "run_dir": run_dir,
        "evaluator_sha_actual": sha(os.path.join(HERE, "appsplus_eval_v2.py")),
        "oracle_sha_actual": sha(os.path.join(HERE, "appsplus_contract_oracle.py")),
        "skillopt_evaluator_sha_actual": sha(SKILLOPT_EVAL),
        "n_items": len(recs), "n_valid": len(valid), "n_infra": len(infra),
        "infra_ids": infra,
        "infra_ratio": len(infra) / len(recs) if recs else None,
        "bad_excluded": sorted(bad & {r["id"] for r in recs}),
        "valid_pass_v2": n_pass, "valid_pass_rate_v2": (n_pass / len(valid)) if valid else None,
        "valid_pass_v1": n_pass_v1,
        "v2_vs_v1_flips": sorted(r["id"] for r in valid if isinstance(r.get("hard_v1"), int)
                                 and (r["hard"] == 1) != (r.get("hard_v1") == 1)),
        "hard_v1_exc": sum(1 for r in valid if isinstance(r.get("hard_v1"), str)),
        "error_type_dist": dict(sorted(err.items(), key=lambda kv: -kv[1])),
        "error_type_by_route": {k: dict(sorted(v.items(), key=lambda kv: -kv[1]))
                                for k, v in sorted(err_by_route.items())},
        "partial_coverage_quantiles": _pr_quantiles(valid),
        "n_full_pass": sum(1 for r in valid if _last_pr(r) >= 1.0),
        "n_full_fail": sum(1 for r in valid if _last_pr(r) <= 0),
        "tokens": tok, "by_source": {s: sum(1 for r in recs if r.get("source") == s)
                                     for s in ("reuse", "live")},
        "counting_closed": len(valid) + len([r for r in ok if r["id"] in bad]) + len(infra) == len(recs),
        "notes": "infra 与契约坏题不进分母; 失败明细见 responses/<id>.json",
    }
    atomic_json(os.path.join(run_dir, "summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
