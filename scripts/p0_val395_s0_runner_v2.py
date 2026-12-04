#!/usr/bin/env python3
"""P0 阶段 1: val 395 全量 S₀ 基线 runner — evaluator v2 版 (需预算批准后才 --run)。

与 scripts/p0_val395_s0_runner.py 的区别 (只改调度层, 协议一致):
  * 判分走 evaluator v2 (`appsplus_eval_v2.evaluate_v2`, 冻结 sha 校验), 不再用 v1 `_evaluate_d5`;
    记录 v1 hard 作对照字段 `hard_v1`, 主判分字段 `hard` = v2。
  * 复用缓存按 manifest 校验 sha256 后使用, 不重复生成已有合格缓存。
  * 逐题持久化: response / extracted_code / v2 明细 (hard/soft/pass_rate/fail_reason/error_type/route) /
    usage / n_calls; 断点续跑 (responses/<id>.json 已存在且 agent_ok 即跳过)。
  * infra (agent_ok=False, 即生成本身异常) 超过 5% 立即暂停 (stall 其余), 不计入模型失败。
  * 运行版本固化: protocol.json 记录所有 sha、模型/解码配置、reuse manifest。

用法:
  python scripts/p0_val395_s0_runner_v2.py --check        # 启动前校验 (0 API)
  python scripts/p0_val395_s0_runner_v2.py --run --workers 8
  python scripts/p0_val395_s0_runner_v2.py --finalize <run_dir>
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT = "/data/zhuldz/lunwen"
HERE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE
            and not os.path.abspath(p or ".").startswith(os.path.join(HERE, "code"))]
sys.path = [p for p in sys.path if p]  # 空串(=cwd)在 chdir 后可能解析到 HERE/code, 移除
sys.path.insert(0, os.path.join(HERE, "code"))
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, HERE)  # 必须在 code/ 之前解析 T (code/ 下是 720 行旧版, 无 _evaluate_d5)

import yaml  # noqa: E402

_PROV = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"),
                            encoding="utf-8"))["providers"]["deepseek-v4-flash"]
os.environ["QWEN_CHAT_API_KEY"] = _PROV["api_key"]      # 仅供本进程, 不打印/不落盘
# 硬守卫 (#158b): 非 --run 路径 (--check / --finalize / --seed-run-only) 一律禁止联网。
# 在 main() 里根据 argv 设置; 任何 live 调用前都会检查本标志, 防"finalize 误触 API"。
API_ALLOWED = False

import skillopt  # noqa: E402
if not os.path.abspath(skillopt.__file__).startswith("/data/zhuldz/skillopt/skillopt/"):
    raise SystemExit(f"skillopt resolved to {skillopt.__file__}, expected upstream")
import tf_skill_optimizer_appsplus as T  # noqa: E402
import appsplus_eval_v2 as V2  # noqa: E402
from tf_skill_optimizer_appsplus import appsplus_evaluate as _appsplus_evaluate  # noqa: E402
from skillopt.model import qwen_backend as _QB  # noqa: E402
from skillopt.model.qwen_backend import TARGET_CONFIG  # noqa: E402
from json2parquet_skillopt import truncate_test_code as _truncate  # noqa: E402

assert os.path.abspath(T.__file__) == os.path.join(HERE, "tf_skill_optimizer_appsplus.py"), T.__file__
assert hasattr(T, "_evaluate_d5") and hasattr(T, "_build_system") and hasattr(T, "_build_user")

for _k, _v in {"TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
               "QWEN_CHAT_ENABLE_THINKING": "false", "QWEN_CHAT_MAX_RPM": "20",
               "QWEN_CHAT_BURST": "2"}.items():
    os.environ.setdefault(_k, _v)

SPLIT_DIR = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"
CONTRACT_DIR = os.path.join(ROOT, "outputs/rq3/p0_2_contract")
OUT_ROOT = os.path.join(ROOT, "outputs/rq3/p0_stage1_val395_s0")
CHUNK = 25
STAGE = "p0_stage1_val395_s0"
INFRA_PAUSE_RATIO = 0.05

# 跨运行硬预算 (#20): --run 时必须给出 --budget-cap (或已批准提案), 账本累加在 OUT_ROOT 下,
# 超限硬停。BudgetExceeded 属基础设施中止 (非模型失败), 不计入 infra 比例, 不写 responses/。
from p0_budget_guard import BudgetGuard, BudgetExceeded  # noqa: E402
BUDGET = None
BUDGET_LEDGER = os.path.join(OUT_ROOT, "_budget", STAGE + ".jsonl")

# --- 冻结的 v2 实现 (docs/p0_evaluator_v2_acceptance_20261202.md §G) ---
EXPECTED_SHA = {
    # 6c3e5744 = v2 + stdin_verdict / stdin_majority_k / stdin_pair_trials
    #            (#157 统一判定协议, 测试 21/21); stdin 判定语义不变, 仅新增可复现协议层。
    # 706f08b7 = 冻结的 stage1 运行版本 (run_20261202_124620/protocol.json 记录 706f08b7,
    # 不重写冻结运行; 旧 run 的复判按 protocol.json 里记录的版本解释)。
    "appsplus_eval_v2.py":
        "6c3e57449e07088969458dad09dc0993a97fa471e42d2866d9e5c9f1b99b1650",
    "appsplus_contract_oracle.py":
        "a5d40b7fb3af66d3ad9dc2d63e69f8ffc6ee17112b19a8fa6223d0613e5443c2",
    "skillopt_evaluator":
        "b01ddbf6968971157ce9d306a1d884fac9b22bde4e4de4c72bec9f4b42a6b6b5",
}
SKILLOPT_EVAL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/evaluator.py"

# --- 复用的 99 道合格缓存 (已验收: v2 重判与 v1 一致) ---
REUSE_CACHE = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
               "tf48-arm1-full-20261117/run_20261118_091052/s0_cache_val_d5.json")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_val_items():
    return json.load(open(os.path.join(SPLIT_DIR, "val/items.json"), encoding="utf-8"))


def bad_val_ids():
    p = os.path.join(CONTRACT_DIR, "contract_val_rerun_v2.json")
    if not os.path.exists(p):
        return None
    bad = []
    for r in json.load(open(p, encoding="utf-8")):
        n = r.get("n_pairs") or 0
        g = r.get("oracle_pass_guarded")
        if "oracle_exception" in r.get("defects", []) or (n and g is not None and g < n):
            bad.append(str(r["id"]))
    return bad


def load_reuse(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = d.values() if isinstance(d, dict) else d
    return {str(r["id"]): r for r in rows if r.get("agent_ok") and r.get("response")}


def verify_manifest():
    """启动前硬校验: v2 实现 sha / skillopt evaluator / val 前缀 / reuse cache。"""
    got = {
        "appsplus_eval_v2.py": sha(os.path.join(HERE, "appsplus_eval_v2.py")),
        "appsplus_contract_oracle.py": sha(os.path.join(HERE, "appsplus_contract_oracle.py")),
        "skillopt_evaluator": sha(SKILLOPT_EVAL),
    }
    diffs = {k: (EXPECTED_SHA[k], got[k]) for k in EXPECTED_SHA if EXPECTED_SHA[k] != got[k]}
    reuse = load_reuse(REUSE_CACHE) if os.path.exists(REUSE_CACHE) else {}
    items = load_val_items()
    ids = {str(it["id"]) for it in items}
    reuse_in_val = [k for k in reuse if k in ids]
    return {"sha_ok": not diffs, "sha_diffs": diffs, "sha_actual": got,
            "n_val": len(items), "bad_ids": bad_val_ids(),
            "n_reuse_total": len(reuse), "n_reuse_in_val": len(reuse_in_val),
            "reuse_cache_sha": sha(REUSE_CACHE) if os.path.exists(REUSE_CACHE) else None,
            "model": {"deployment": TARGET_CONFIG.deployment, "base_url": TARGET_CONFIG.base_url,
                      "temperature": TARGET_CONFIG.temperature,
                      "enable_thinking": bool(TARGET_CONFIG.enable_thinking),
                      "max_completion_tokens": 16384},
            "s0_skill_sha": sha(S0_SKILL),
            "evaluator": "appsplus_eval_v2.evaluate_v2"}


def _runtime_test_code(item):
    # 不加 truncate: 与生产 run_one 一致 (按 test_code 大小升序, 保留原始顺序)。
    # 加 truncate 会按 pair 字节重排多 pair 值 → 与 stdin 消费顺序错位 (2009 即此因)。
    tc = item["test_code"]
    return tc if isinstance(tc, str) else json.dumps(tc)


def evaluate(item, response):
    # 默认**串行**调用本函数 (#157 契约 v3): v2 串行对同一 response 确定, 不需多数票。
    # 4096-并行切片下调用者必须改用 V2.stdin_majority_k 等多数协议 (见
    # docs/p0_evaluator_contract_v3_stdin_protocol.md), 否则 4519 类题会翻转。
    tc = _runtime_test_code(item)
    q = str(item.get("question", ""))
    if V2.route_fast(tc, q, "") == "stdin":
        # stdin 题: 同一 evaluator 对该 response 曾给出一致结果 (缓存处 + Flash val100 重判 65/65),
        # 本次落盘时却出现 705 单次 0 次次 1 的波动 → 生产口径为单次, 取 3 次多数, 全 local。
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
            # v1 对照: 与生产分流一致, fncall 题走 D5 fn-call harness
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


def run_one(item, skill_content, run_dir, reused=None, pause=None, counter=None):
    qid = str(item["id"])
    out = {"id": qid, "difficulty": item.get("difficulty", "?"), "hard": 0, "soft": 0.0,
           "pass_rate": [-3.0], "agent_ok": False, "fail_reason": "", "response": None,
           "extracted_code": None, "finish_reason": None, "latency_s": None,
           "source": "live" if reused is None else "reuse",
           "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "n_calls": 0}
    # 断点续跑: 已有合格 response 直接跳过
    rp = os.path.join(run_dir, "responses", qid + ".json")
    if os.path.exists(rp):
        try:
            prev = json.load(open(rp, encoding="utf-8"))
            # 合格 = 生成成功 且 v1 对照字段已落 (旧版 null 字段视为未完成 → 仅本地重算, 不调 API)
            if (prev.get("agent_ok") and prev.get("response")
                    and prev.get("hard_v1") is not None):
                return {k: prev.get(k) for k in out}
        except Exception:  # noqa: BLE001
            pass
    if pause is not None and pause["paused"]:
        raise InfraPause(qid)
    t0 = time.time()
    try:
        if reused is not None:
            ev = evaluate(item, reused["response"])
            out.update(ev)
            out.update({"agent_ok": True, "response": reused["response"],
                        "extracted_code": reused.get("code"),
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "n_calls": 0})
        else:
            if not API_ALLOWED:
                raise RuntimeError("API 被全局守卫禁止 (非 --run 路径); 拒绝发请求")
            if BUDGET is not None:  # 跨运行硬预算: 每次尝试先记账放行, 超限硬停
                BUDGET.reserve(slot=f"val:{qid}", attempt=0)
            system = T._build_system(skill_content)
            user = T._build_user(item)
            response, usage = _QB.chat_target(system=system, user=user, max_completion_tokens=16384,
                                              retries=5, stage=STAGE, timeout=300)
            u = usage or {}
            out["n_calls"] = int(u.get("n_calls", 1) or 1)
            ev = evaluate(item, response)
            out.update(ev)
            out.update({"agent_ok": True, "response": response,
                        "extracted_code": ev.get("code"),
                        "usage": {k: int(u.get(k, 0) or 0) for k in ("prompt_tokens", "completion_tokens")}})
    except InfraPause:
        raise
    except BudgetExceeded:
        raise  # 预算耗尽 = 基础设施中止, 不是模型失败, 不得写入 responses/
    except Exception as e:  # noqa: BLE001  生成本身异常 → infra, 不进失败池
        out["fail_reason"] = (f"infra: {e!r}")[:500]
    out["latency_s"] = round(time.time() - t0, 2)
    atomic_json(rp, out)
    return {k: v for k, v in out.items() if k not in ("response", "extracted_code")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--finalize", metavar="RUN_DIR")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="仅调试用; 生产不设")
    ap.add_argument("--seed-run", metavar="RUN_DIR",
                    help="同一 run 目录离线补齐 hard_v1 用: 仅导入 live 条目的生成产物, 不发请求")
    ap.add_argument("--budget-cap", type=int, default=0,
                    help="跨运行累计硬预算 (调用次数); --run 必须显式给出且 >0")
    ap.add_argument("--budget-proposal", metavar="JSON",
                    help="已批准预算提案文件; 若给出则 cap 取自其中, 覆盖 --budget-cap")
    args = ap.parse_args()

    global API_ALLOWED, BUDGET
    if args.finalize:
        return finalize(args.finalize)

    # 只有真正 --run 才允许联网; --check / 其余路径 API_ALLOWED 保持 False。
    API_ALLOWED = bool(args.run)
    if args.run:
        cap = args.budget_cap
        if args.budget_proposal:
            pj = json.load(open(args.budget_proposal, encoding="utf-8"))
            if pj.get("status") != "APPROVED":
                raise SystemExit(f"预算提案未批准: {args.budget_proposal} status={pj.get('status')}")
            cap = int(pj["cap"])
        if cap <= 0:
            raise SystemExit("--run 必须给出 --budget-cap >0 或已批准的 --budget-proposal")
        BUDGET = BudgetGuard(ledger=BUDGET_LEDGER, cap=cap, stage=STAGE,
                             proposal=args.budget_proposal)
        print(f"[budget] cap={cap} ledger={BUDGET_LEDGER} used={BUDGET.used()}", flush=True)

    vm = verify_manifest()
    print(json.dumps(vm, ensure_ascii=False, indent=1))
    if not vm["sha_ok"]:
        raise SystemExit("MANIFEST SHA MISMATCH — 拒绝启动")
    if not args.run:
        print("[check] 校验通过; 未发请求")
        return

    items = load_val_items()
    bad = set(bad_val_ids() or [])
    reuse = load_reuse(REUSE_CACHE)
    # 只评测有效题 (排除契约坏题), 不重发已有合格缓存
    todo_items = [it for it in items if str(it["id"]) not in bad]
    reused = [it for it in todo_items if str(it["id"]) in reuse]
    live = [it for it in todo_items if str(it["id"]) not in reuse]
    if args.limit:
        live = live[:args.limit]
    print(f"[plan] valid={len(todo_items)} reuse={len(reused)} live={len(live)} "
          f"bad_excluded={sorted(bad)}", flush=True)

    run_dir = os.path.join(OUT_ROOT, "run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    for sub in ("chunks", "responses"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    if args.seed_run:
        seeded = 0
        for f in os.listdir(os.path.join(args.seed_run, "responses")):
            o = json.load(open(os.path.join(args.seed_run, "responses", f), encoding="utf-8"))
            if o.get("source") == "live" and o.get("agent_ok") and o.get("response"):
                atomic_json(os.path.join(run_dir, "responses", f), o)
                seeded += 1
        print(f"[seed] imported {seeded} live responses from {args.seed_run}", flush=True)
        if args.limit:
            raise SystemExit("--seed-run 不可与 --limit 同用")
    proto = dict(vm)
    proto.update({"stage": STAGE, "run_dir": run_dir, "n_valid": len(todo_items),
                  "n_reuse": len(reused), "n_live": len(live), "bad_excluded": sorted(bad),
                  "item_ids_sha256": hashlib.sha256(
                      ",".join(str(it["id"]) for it in items).encode()).hexdigest(),
                  "reuse_manifest": REUSE_CACHE, "reuse_manifest_sha": vm["reuse_cache_sha"],
                  "persist": "response/extracted_code/v2(hard/soft/pass_rate/fail_reason/error_type/route)/"
                             "usage(prompt+completion+total)/n_calls/hard_v1",
                  "infra_pause_ratio": INFRA_PAUSE_RATIO})
    atomic_json(os.path.join(run_dir, "protocol.json"), proto)
    print(f"run_dir={run_dir}", flush=True)
    skill_content = open(S0_SKILL, encoding="utf-8").read()

    pause = {"paused": False, "reason": None}
    lock = threading.Lock()
    counts = {"done": 0, "infra": 0}
    budget_cap = len(live)

    def do(it, rej):
        try:
            r = run_one(it, skill_content, run_dir, rej, pause, counts)
        except InfraPause:
            return None
        with lock:
            counts["done"] += 1
            if not r.get("agent_ok"):
                counts["infra"] += 1
                ratio = counts["infra"] / max(counts["done"], 1)
                if counts["done"] >= 20 and ratio > INFRA_PAUSE_RATIO and not pause["paused"]:
                    pause["paused"] = True
                    pause["reason"] = f"infra {counts['infra']}/{counts['done']}={ratio:.1%}"
                    print(f"[PAUSE] {pause['reason']}", flush=True)
        return r

    all_items = reused + live
    nch = (len(all_items) + CHUNK - 1) // CHUNK
    for ci in range(nch):
        if pause["paused"]:
            print(f"[stopped] {pause['reason']}; 剩余断点续跑", flush=True)
            break
        part = all_items[ci * CHUNK:(ci + 1) * CHUNK]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(do, it, reuse.get(str(it["id"]))) for it in part]
            recs = [f.result() for f in as_completed(futs)]
        recs = [r for r in recs if r is not None]
        atomic_json(os.path.join(run_dir, "chunks", f"chunk_{ci:03d}.json"), recs)
        print(f"chunk {ci+1}/{nch} done ({len(recs)} items, infra_total={counts['infra']})", flush=True)
    print(f"live_budget_used={counts['done'] - len(reused)} / cap {budget_cap}", flush=True)
    print(f"run_dir={run_dir}")


def _pr_quantiles(valid):
    prs = sorted(r["pass_rate"] for r in valid
                 if isinstance(r.get("pass_rate"), (int, float)) and 0 < r["pass_rate"] < 1)
    if not prs:
        return {}
    import statistics
    return {"n_partial": len(prs), "mean": round(statistics.mean(prs), 3),
            "median": prs[len(prs) // 2]}


def finalize(run_dir):
    # 以 responses/<id>.json (全字段, 原子写) 为准; chunks 仅为运行日志
    rdir = os.path.join(run_dir, "responses")
    recs = [json.load(open(os.path.join(rdir, fn), encoding="utf-8")) for fn in sorted(os.listdir(rdir))]
    bad = set(bad_val_ids() or [])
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
        # 复现冻结: 实际用于本次 finalize 的 evaluator/oracle/skillopt sha (取自代码本体, 非期望值)。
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
        # 失败题按覆盖率拆分 (#157): 零覆盖=无规则跑通; 无覆盖率(TFE/Timeout/−1 等)单列。
        # error_type 把零覆盖也记作 PartialFailure, 故 PartialFailure 数 ≠ 本 partial 题数。
        "fail_coverage": {
            "partial_0_lt_pr_lt_1": sum(1 for r in valid if isinstance(r.get("pass_rate"), (int, float))
                                        and 0 < r["pass_rate"] < 1),
            "zero_coverage_pr_eq_0": sum(1 for r in valid if isinstance(r.get("pass_rate"), (int, float))
                                         and r["pass_rate"] == 0 and r["hard"] == 0),
            "no_coverage": sum(1 for r in valid if not isinstance(r.get("pass_rate"), (int, float))
                               and r["hard"] == 0),
        },
        "n_full_pass": sum(1 for r in valid if _last_pr(r) >= 1.0),
        "n_full_fail": sum(1 for r in valid if _last_pr(r) <= 0),
        "tokens": tok, "by_source": {s: sum(1 for r in recs if r.get("source") == s)
                                     for s in ("reuse", "live")},
        "counting_closed": len(valid) + len([r for r in ok if r["id"] in bad]) + len(infra) == len(recs),
        "notes": "infra (agent_ok=False) 与契约坏题不进分母; 失败明细见 responses/<id>.json",
    }
    atomic_json(os.path.join(run_dir, "summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
