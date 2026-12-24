#!/usr/bin/env python3
# ⚠️ HISTORICAL v1 (2026-12-17): superseded by scripts/p0_val395_s0_runner_v2.py (evaluator v2, per-item persistence). Do not use for new runs.
"""P0-3: val 395 全量 S₀ 评测 runner (0 API 就绪, 本轮不发请求).

背景 (docs/p0_3_train_val_expansion_recommendation.md §6/§7): 门控分辨率受 val cache 只覆盖 100/395
限制 (sd ≈ 5 pp)。本脚本把同一调用路径从 100 题扩到 395 题, 且**每道题都持久化 response /
extracted code / pass 明细** (Issue #140), 以便失败可归因、可离线重判。

调用路径与已冻结的 val100 基线逐项对齐 (phase3b_static_baseline_2765.py / launch_tf_appsplus_routing.sh):
  T._build_system(initial.md) + T._build_user(item) → chat_target(temp 0, no think, 16384) → T._evaluate_d5
不修改 SkillOpt / optimizer / oracle 任何代码; 本文件只是调度层。

用法:
  # 就绪自检 (不发请求): 题库加载 / split 校验 / 既有 val100 覆盖统计 / 协议哈希
  python scripts/p0_val395_s0_runner.py --dry-run
  # (下一轮经预算批准后) 执行; 断点续跑, 已完成的题不重发
  python scripts/p0_val395_s0_runner.py --run --workers 8

产物 (新目录, 不覆盖历史):
  outputs/rq3/p0_3_val395_s0/run_<ts>/chunks/chunk_XXX.json   每块原子写 (tmp+rename)
  outputs/rq3/p0_3_val395_s0/run_<ts>/protocol.json            协议快照 + 文件 sha256
  outputs/rq3/p0_3_val395_s0/run_<ts>/responses/<id>.json      逐题完整响应 (response 全文)
  汇总: --finalize → summary.json (valid/infra 分离, 坏题排除, 全量 pass rate)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

ROOT = "/data/zhuldz/lunwen"
HERE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
# 与 phase3b 一致: HERE 与 HERE/code 出 sys.path, 上游 skillopt 置顶
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE
            and not os.path.abspath(p or ".").startswith(os.path.join(HERE, "code"))]
sys.path.insert(0, HERE)
sys.path.insert(0, "/data/zhuldz/skillopt")

import yaml  # noqa: E402

_PROV = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"),
                            encoding="utf-8"))["providers"]["deepseek-v4-flash"]
os.environ["QWEN_CHAT_API_KEY"] = _PROV["api_key"]      # 仅供本进程, 不打印/不落盘

import skillopt  # noqa: E402
if not os.path.abspath(skillopt.__file__).startswith("/data/zhuldz/skillopt/skillopt/"):
    raise SystemExit(f"skillopt resolved to {skillopt.__file__}, expected upstream")
import tf_skill_optimizer_appsplus as T  # noqa: E402
from skillopt.model import qwen_backend as _QB  # noqa: E402
from skillopt.model.qwen_backend import TARGET_CONFIG  # noqa: E402
from json2parquet_skillopt import truncate_test_code as _truncate  # noqa: E402

for _k, _v in {"TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
               "QWEN_CHAT_ENABLE_THINKING": "false", "QWEN_CHAT_MAX_RPM": "20",
               "QWEN_CHAT_BURST": "2"}.items():
    os.environ.setdefault(_k, _v)

SPLIT_DIR = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
FULL_SPLIT = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
              "appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42")
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"
CONTRACT_DIR = os.path.join(ROOT, "outputs/rq3/p0_2_contract")
OUT_ROOT = os.path.join(ROOT, "outputs/rq3/p0_3_val395_s0")
CHUNK = 50
STAGE = "p0_3_val395_s0"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=None)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_val_items():
    """val 395 (capped 全量)。断言它是 full 2:1:7 seed42 val 的精确前缀 (扩容不改变已有 id)。"""
    items = json.load(open(os.path.join(SPLIT_DIR, "val/items.json"), encoding="utf-8"))
    full = json.load(open(os.path.join(FULL_SPLIT, "val/items.json"), encoding="utf-8"))
    full = list(full.values()) if isinstance(full, dict) else full
    ids = [str(it["id"]) for it in items]
    assert ids == [str(it["id"]) for it in full[:len(items)]], "capped val 不是 full val 前缀"
    return items


def bad_val_ids():
    """契约坏题 (Issue #151 修复后): strict 口径 — oracle_exception 或 守卫后参考解不全过。"""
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


def existing_s0_caches():
    """已有 S₀ cache (逐文件名如实列出), 只读; 不猜结构, 避免把"找不到"当成"不存在"。"""
    base = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline")
    hits = []
    for dirpath, _dirs, files in os.walk(base):
        for fn in files:
            if fn.endswith(".json") and ("val" in fn and "s0" in fn.lower() or "val100" in fn):
                hits.append(os.path.join(dirpath, fn))
    return sorted(hits)


def protocol(items):
    return {
        "purpose": "P0-3 val 395 全量 S₀ 基线 (门控分辨率提升), 每題持久化 response (#140)",
        "stage": STAGE, "n_items": len(items),
        "item_ids_sha256": hashlib.sha256(",".join(str(it["id"]) for it in items).encode()).hexdigest(),
        "file_sha256": {
            "val_items": sha(os.path.join(SPLIT_DIR, "val/items.json")),
            "s0_skill": sha(S0_SKILL),
            "optimizer_used": sha(T.__file__),
            "qwen_backend": sha(_QB.__file__),
            "evaluator_symbol": hashlib.sha256(("_evaluate_d5@" + T.__file__).encode()).hexdigest(),
        },
        "model_call": {"backend": "qwen_chat", "base_url": TARGET_CONFIG.base_url,
                       "deployment": TARGET_CONFIG.deployment,
                       "temperature": TARGET_CONFIG.temperature,
                       "max_completion_tokens": 16384, "enable_thinking": bool(TARGET_CONFIG.enable_thinking),
                       "retries": 5, "timeout_s": 300, "workers": "CLI --workers"},
        "prompt_builders": ["T._build_system(S0_SKILL)", "T._build_user(item)"],
        "evaluator": "T._evaluate_d5(response, test_code, question)  (生产评判口径, 与 val100 一致)",
        "persist": "每題 response 全文 + extracted_code + hard/soft/pass_rate/fail_reason/usage/finish_reason",
    }


def _extract_code(resp):
    """与 _evaluate_d5 内部抽取同口径的只读副本, 仅用于持久化展示 (不参与判分)。"""
    try:
        fn = getattr(T, "_extract_code", None)
        return fn(resp) if callable(fn) else None
    except Exception:  # noqa: BLE001
        return None


REUSE_CACHE = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
               "tf48-arm1-full-20261117/run_20261118_091052/s0_cache_val_d5.json")


def load_reuse(path):
    """复用既有 val100 S₀ 响应文本。只取 response (同 S₀ skill / 同 _build_user / temp0), pass 不用旧值。"""
    if not path or not os.path.exists(path):
        return {}
    d = json.load(open(path, encoding="utf-8"))
    rows = d.values() if isinstance(d, dict) else d
    return {str(r["id"]): r["response"] for r in rows if r.get("agent_ok") and r.get("response")}


def _runtime_test_code(item):
    """运行时形态 (与 load_split(truncate=True) 一致)。

    Issue #152: split 原文件里 fncall 题 stdin[0] 是原生 list, 直接喂 _evaluate_d5 会因
    ast.literal_eval(list) 抛错而静默退回 stdin 路径 → fncall 题假 fail。必须先 truncate。
    """
    tc = item["test_code"]
    return _truncate(tc if isinstance(tc, str) else json.dumps(tc))


def rejudge(item, response, source):
    """在当前生产 evaluator 下重判给定响应; 不发请求。"""
    try:
        ev = T._evaluate_d5(response, _runtime_test_code(item), str(item.get("question", "")))
        return {"hard": ev["hard"], "soft": ev["soft"], "pass_rate": ev["pass_rate"],
                "agent_ok": True, "fail_reason": (ev.get("fail_reason") or "")[:1000]}
    except Exception as e:  # noqa: BLE001
        return {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "agent_ok": False,
                "fail_reason": f"rejudge-exception[{source}]: {e!r}"[:500]}


def run_one(item, skill_content, run_dir, reused_response=None):
    qid = str(item["id"])
    out = {"id": qid, "difficulty": item.get("difficulty", "?"), "hard": 0, "soft": 0.0,
           "pass_rate": -3.0, "agent_ok": False, "fail_reason": "", "response": None,
           "extracted_code": None, "finish_reason": None, "latency_s": None, "source": "live",
           "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    t0 = time.time()
    try:
        if reused_response is not None:
            out["source"] = "reuse"
            out.update(rejudge(item, reused_response, "reuse"))
            out["response"] = reused_response
            out["extracted_code"] = _extract_code(reused_response)
            atomic_json(os.path.join(run_dir, "responses", qid + ".json"), out)
            out["latency_s"] = round(time.time() - t0, 3)
            return {k: v for k, v in out.items() if k not in ("response", "extracted_code")}
        system = T._build_system(skill_content)
        user = T._build_user(item)
        response, usage = _QB.chat_target(system=system, user=user, max_completion_tokens=16384,
                                          retries=5, stage=STAGE, timeout=300)
        ev = T._evaluate_d5(response, _runtime_test_code(item), str(item.get("question", "")))
        u = usage or {}
        out.update({"hard": ev["hard"], "soft": ev["soft"], "pass_rate": ev["pass_rate"],
                    "agent_ok": True, "fail_reason": (ev.get("fail_reason") or "")[:1000],
                    "response": response, "extracted_code": _extract_code(response),
                    "usage": {k: u.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}})
    except Exception as e:  # noqa: BLE001
        out["fail_reason"] = f"exception: {e!r}"[:500]
    out["latency_s"] = round(time.time() - t0, 2)
    atomic_json(os.path.join(run_dir, "responses", qid + ".json"), out)
    # chunk 记录瘦身: 全文在 responses/, chunk 只存索引 + 判分
    return {k: v for k, v in out.items() if k not in ("response", "extracted_code")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="实际发请求 (需预算批准)")
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--finalize", metavar="RUN_DIR")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reuse-cache", default=REUSE_CACHE,
                    help="既有 S₀ 响应 (只复用 response 文本, pass 一律用当前 evaluator 重判)")
    ap.add_argument("--rejudge-only", action="store_true",
                    help="不发请求: 用 --reuse-cache 覆盖的题在当前 evaluator 下离线重判 (0 API)")
    args = ap.parse_args()

    if args.finalize:
        return finalize(args.finalize)

    items = load_val_items()
    bad = bad_val_ids()
    pv = protocol(items)
    print(json.dumps({"n_val": len(items), "bad_ids": bad,
                      "item_ids_sha256": pv["item_ids_sha256"],
                      "existing_s0_caches": existing_s0_caches()}, ensure_ascii=False, indent=1))
    if not args.run and not args.rejudge_only:
        print("[dry-run] 题库/协议就绪; 未发请求。协议见 --run 时写入 protocol.json")
        print(json.dumps(pv["file_sha256"], indent=1))
        return

    tag = "rejudge_" if args.rejudge_only else "run_"
    run_dir = os.path.join(OUT_ROOT, tag + datetime.now().strftime("%Y%m%d_%H%M%S"))
    for sub in ("chunks", "responses"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    atomic_json(os.path.join(run_dir, "protocol.json"), pv)
    skill_content = open(S0_SKILL, encoding="utf-8").read()

    # 断点续跑: 已有 chunk 的 id 跳过
    done = {}
    for fn in sorted(os.listdir(os.path.join(run_dir, "chunks"))):
        for r in json.load(open(os.path.join(run_dir, "chunks", fn), encoding="utf-8")):
            done[str(r["id"])] = r
    todo = [it for it in items if str(it["id"]) not in done]
    reuse = load_reuse(args.reuse_cache)
    if args.rejudge_only:
        todo = [it for it in todo if str(it["id"]) in reuse]
    elif reuse:
        print(f"[reuse] {sum(1 for it in todo if str(it['id']) in reuse)} 题复用既有 response, 重判不入模型调用", flush=True)
    if args.limit:
        todo = todo[:args.limit]
    nch = (len(todo) + CHUNK - 1) // CHUNK
    for ci in range(nch):
        part = todo[ci * CHUNK:(ci + 1) * CHUNK]
        # Issue #152: -j 并发时 6s/pair 超时在高负载下假失败; 离线复判强制串行
        workers = 1 if args.rejudge_only else args.workers
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, it, skill_content, run_dir, reuse.get(str(it["id"])))
                    for it in part]
            recs = [f.result() for f in as_completed(futs)]
        atomic_json(os.path.join(run_dir, "chunks", f"chunk_{ci:03d}.json"), recs)
        print(f"chunk {ci+1}/{nch} done ({len(recs)} items)", flush=True)
    print(f"run_dir={run_dir}")


def finalize(run_dir):
    recs = []
    for fn in sorted(os.listdir(os.path.join(run_dir, "chunks"))):
        recs += json.load(open(os.path.join(run_dir, "chunks", fn), encoding="utf-8"))
    bad = set(bad_val_ids() or [])
    ok = [r for r in recs if r.get("agent_ok")]
    valid = [r for r in ok if r["id"] not in bad]
    infra = [r["id"] for r in recs if not r.get("agent_ok")]
    n_pass = sum(1 for r in valid if r["hard"] == 1)
    summary = {
        "run_dir": run_dir, "n_items": len(recs), "n_valid": len(valid), "n_infra": len(infra),
        "infra_ids": infra, "bad_excluded": sorted(bad & {r["id"] for r in recs}),
        "valid_pass": n_pass, "valid_pass_rate": (n_pass / len(valid)) if valid else None,
        "n_full_pass": sum(1 for r in valid if r["pass_rate"] >= 1.0),
        "n_full_fail": sum(1 for r in valid if r["pass_rate"] <= 0 and r["fail_reason"]),
        "notes": "infra (agent_ok=False) 与契约坏题不进入分母; 失败明细见 responses/<id>.json",
    }
    atomic_json(os.path.join(run_dir, "summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
