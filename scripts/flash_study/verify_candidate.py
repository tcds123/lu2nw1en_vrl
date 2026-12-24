#!/usr/bin/env python3
"""Flash Thinking study — independent paired re-test of an evolved candidate vs parent S₀.

用户要求 (2026-12-17): 对 evolver 产出的正向候选 a650639fd7 做独立配对重测,
- 完整 select71, 相同 32K 配置, Flash Thinking ON
- 给予充足评价时间, 不丢弃未完成题目 (无 deadline abandon)
- 分别报告相对实际父本 S₀ 和相对 S₀ cache 基线的收益
- 明确 val_ci 的统计定义

实现: 直接调 tf_global_v2_math.eval_paired (cand_skill, base_skill=S₀),
  eval_deadline_s=None (不设 deadline, 不丢题),
  全程 trace 落盘, 逐样本 capture_cb 落 samples.jsonl.
  另外: 单独跑一次 eval_paired(cand, cand) 作 identity sanity check (delta≈0).

用法:
  python scripts/flash_study/verify_candidate.py \
    --cand outputs/.../cand_a650639fd7.md \
    --base outputs/.../parent_s0_68571cb2a6.md \
    --k 3 --max-tokens 32768 --workers 15 \
    --out outputs/.../candidate_verify/verify_a650639fd7
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from statistics import mean, median

# paths
LUNWEN = "/data/zhuldz/lunwen"
SE = f"{LUNWEN}/rl/train/verl1/skill_evolution"
RUNF = f"{SE}/runf_lib"
SKILLOPT = "/data/zhuldz/skillopt"
for p in (f"{LUNWEN}/scripts", SE, RUNF, SKILLOPT):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TARGET_BACKEND", "qwen_chat")
os.environ.setdefault("OPTIMIZER_BACKEND", "qwen_chat")
# 关键: QWEN_CHAT_MAX_TOKENS 必须在 import qwen_backend 之前设, 否则 TARGET_CONFIG
# 用默认值 8000 锁定 max_tokens, token_limit=min(max_completion_tokens, 8000)=8000 → 86% 截断.
os.environ.setdefault("QWEN_CHAT_MAX_TOKENS", "32768")
os.environ.setdefault("TARGET_QWEN_CHAT_MAX_TOKENS", "32768")

from skillopt.model import qwen_backend
import flash_thinking_patch
flash_thinking_patch.install(qwen_backend, enable_thinking=True)
# 双保险: 直接设 TARGET_CONFIG 单例的 max_tokens (防止 config 在 import 时已用默认 8000 锁定)
qwen_backend.TARGET_CONFIG.max_tokens = 32768
qwen_backend.TARGET_CONFIG.use_max_completion_tokens = True
print(f"[verify] TARGET_CONFIG.max_tokens={qwen_backend.TARGET_CONFIG.max_tokens} "
      f"use_max_completion_tokens={qwen_backend.TARGET_CONFIG.use_max_completion_tokens}", flush=True)

from tf_global_v2_math import eval_paired, load_split, bootstrap_ci_lower, set_temp, EVAL_TEMP

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"


def load_skill(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="候选 skill md")
    ap.add_argument("--base", required=True, help="父本 skill md (S₀)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--identity-check", action="store_true", help="额外跑 cand-vs-cand identity sanity")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    trace_dir = os.path.join(a.out, "trace")
    os.makedirs(trace_dir, exist_ok=True)
    qwen_backend.set_trace_dir(trace_dir)

    os.environ["TF_EVAL_WORKERS"] = str(a.workers)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(a.max_tokens)

    cand = load_skill(a.cand)
    base = load_skill(a.base)
    print(f"[verify] cand={len(cand)} chars  base={len(base)} chars  k={a.k} mt={a.max_tokens}", flush=True)

    # select71 = train + val
    items = load_split(SPLIT, "train", shuffle_seed=0) + load_split(SPLIT, "val", shuffle_seed=0)
    print(f"[verify] select71 items: {len(items)}", flush=True)

    set_temp(EVAL_TEMP)

    # ── 主配对重测: cand vs base (S₀), 无 deadline ──
    print(f"\n[verify] === paired re-test: cand vs S₀ (NO deadline, full 71) ===", flush=True)
    t0 = time.time()
    mp, md, n, per_item, base_per_item = eval_paired(
        items, cand, base, stage="verify_paired", k=a.k,
        eval_deadline_s=None, persist_ctx=None)
    wall = int(time.time() - t0)
    ci = bootstrap_ci_lower(per_item)
    print(f"[verify] cand vs S₀: mean_pass(cand)={mp:.4f} mean_delta={md:.4f} "
          f"n_valid={n} ci_lower={ci:.4f} wall={wall}s", flush=True)

    # cand per-item pass (reconstruct from delta + base_per_item)
    cand_pass_per = {}
    for qid, ds in per_item.items():
        bp = base_per_item.get(qid, 0.0)
        cand_pass_per[qid] = bp + ds[0]
    cand_mean_pass = mean(cand_pass_per.values()) if cand_pass_per else 0.0
    base_mean_pass = mean(base_per_item.values()) if base_per_item else 0.0
    pos = sum(1 for d in per_item.values() if d[0] > 0)
    neg = sum(1 for d in per_item.values() if d[0] < 0)
    zero = sum(1 for d in per_item.values() if d[0] == 0)
    print(f"[verify]   cand_mean_pass={cand_mean_pass:.4f}  base_mean_pass={base_mean_pass:.4f}", flush=True)
    print(f"[verify]   per_item: +{pos} / -{neg} / 0={zero}  (total {len(per_item)})", flush=True)

    # ── identity sanity: cand vs cand (delta 应≈0) ──
    id_mp = id_md = id_n = id_ci = None
    if a.identity_check:
        print(f"\n[verify] === identity check: cand vs cand (delta≈0 expected) ===", flush=True)
        t0 = time.time()
        id_mp, id_md, id_n, id_per, _ = eval_paired(
            items, cand, cand, stage="verify_identity", k=a.k,
            eval_deadline_s=None, persist_ctx=None)
        id_wall = int(time.time() - t0)
        id_ci = bootstrap_ci_lower(id_per)
        print(f"[verify] cand vs cand: mean_delta={id_md:.4f} n={id_n} ci={id_ci:.4f} wall={id_wall}s", flush=True)

    # ── 保存报告 ──
    report = {
        "cand_path": a.cand, "base_path": a.base, "k": a.k, "max_tokens": a.max_tokens,
        "n_items": len(items),
        "paired_cand_vs_s0": {
            "cand_mean_pass": round(cand_mean_pass, 4),
            "base_mean_pass": round(base_mean_pass, 4),
            "mean_delta": round(md, 4),
            "n_valid_pairs": n,
            "ci_lower_bootstrap": round(ci, 4),
            "positive": pos, "negative": neg, "zero": zero,
            "wall_s": wall,
        },
        "identity_check": {
            "mean_delta": round(id_md, 4) if id_md is not None else None,
            "ci_lower": round(id_ci, 4) if id_ci is not None else None,
            "n": id_n,
        } if a.identity_check else None,
        "ci_definition": "bootstrap_ci_lower (tf_global_v2_math:806): 对每题均值 delta 做 n_boot=1000 次有放拔重采样 (random.seed=42), 取重采样均值的第 2.5 百分位 = 双侧 95% CI 下界 [2.5%, 97.5%]. 门控条件: ci_lower > 0. 单位=pass_rate delta.",
        "metric_definition": "eval_paired: 同 EVAL_TEMP/同 items 分两批评 cand 与 base, d_q=cand_pass_q - base_pass_q. mean_pass=仅有效配对的 cand pass 均值. 无 deadline → 不丢题.",
    }
    with open(os.path.join(a.out, "verify_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out, "per_item_delta.json"), "w") as f:
        json.dump({"per_item_delta": {k: v[0] for k, v in per_item.items()},
                   "base_per_item": base_per_item,
                   "cand_per_item": cand_pass_per}, f, ensure_ascii=False, indent=2)
    print(f"\n[verify] report → {a.out}/verify_report.json", flush=True)
    print(f"[verify] per-item → {a.out}/per_item_delta.json", flush=True)


if __name__ == "__main__":
    main()
