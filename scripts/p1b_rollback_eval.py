#!/usr/bin/env python3
"""P1b 冻结复核 — 用 run 缓存/new_code, 对指定 skill 在 val 上做 **单侧** 复核 (仅 S₀-pass 题, 0 Pro API)。

用途: 检验 "route/parse 崩溃是否翻转 A_resguard 裁决"。
  - 已 done 的 gate 轮 (net/resguard) 的逐题 net_val_iter{t}.jsonl 里, S₀-pass 题若 cand_agent_ok=False
    (无限墙钟崩溃) 被 A_resguard 计为 **保守回归** → 可能被误拒。
  - 本脚本只挑这些题, 用**同一冻结 skill** 跑单侧 eval_retention, 得真实 pass/fail, 不改动原产物、
    仅落盘 rollback 复核结果供离线合并。

只 S₀-pass 题 (S₀ 已过 → 不关心救回), 单侧 = 每题 1 次候选代码生成; 仅 val, 不碰 test。
key 从 configs/models_aimp.local.yaml 读 deepseek-v4-pro, 仅入内存, 不打印/不落盘。

用法:
  python scripts/p1b_rollback_eval.py --run_dir <run> --iter 3 \
      [--infra_retries 2] [--ids 1,2,3]      # 默认自动挑 S₀-pass 且 cand_agent_ok=False 的题
"""
import argparse
import json
import os
import sys

import yaml

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "rl/train/verl1/skill_evolution"))

PRO_BASE_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
SPLIT_DIR = os.path.join(ROOT, "data/appsplus_seed42_boltonsplit")


def _inject_pro():
    """⚠️ 必须在 `import tf_skill_optimizer_appsplus` **之前** 调用 (见文件尾部)。
    TARGET_CONFIG / OPTIMIZER_CONFIG 在 skillopt.model.qwen_backend 模块导入时即冻结,
    其 api_key 从 env 读取 (setdefault "")。import 后再改 os.environ **不会**回填到已冻结的
    单例 → key 为空 → 每次调用 HTTP 401。2026-12-14 已复现 (PID 38160 全 224 题 401 即此因)。
    key 仅入内存, 不打印/不落盘。"""
    prov = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"), encoding="utf-8"))[
        "providers"]["deepseek-v4-pro"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = PRO_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-pro"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"


_inject_pro()  # ← 先于下面的 import, 确保 TARGET_CONFIG 冻结时已拿到 key
import tf_skill_optimizer_appsplus as M  # noqa: E402


def _mcnemar(s0, by_id):
    """精确 McNemar (双侧): 仅在 agent_ok 题上配对 (S₀ 全 pass 于本子集)。"""
    import math
    b = c = 0
    for sid, r in by_id.items():
        if not r.get("agent_ok"):
            continue
        c_pass = (r.get("pass_rate", -1) >= 1.0)
        if c_pass:
            b += 1      # S₀ pass & cand pass (保留)
        else:
            c += 1      # S₀ pass & cand fail (真回归)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--iter", type=int, required=True)
    ap.add_argument("--infra_retries", type=int, default=2)
    ap.add_argument("--ids", default=None, help="逗号分隔的题 id (默认自动挑 S₀-pass 且崩溃题)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    pi_path = os.path.join(run_dir, f"net_val_iter{args.iter}.jsonl")
    if not os.path.exists(pi_path):
        raise SystemExit(f"缺 {pi_path}")
    per_item = [json.loads(l) for l in open(pi_path, encoding="utf-8") if l.strip()]

    s0 = json.load(open(os.path.join(run_dir, "s0_cache_val_d5.json"), encoding="utf-8"))
    # 自动挑: S₀-pass (state==1) 且候选 agent_ok=False (崩溃/无限钟) — 这些正是被保守计回归的题
    if args.ids:
        target = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        target = [str(r["id"]) for r in per_item
                  if M._state(s0.get(str(r["id"]), {}).get("pass_rate")) == 1
                  and r.get("cand_agent_ok") is not True]
    print(f"[rollback iter{args.iter}] 待复核 S₀-pass 崩溃题 = {len(target)}")

    skill = open(os.path.join(run_dir, f"skill_iter{args.iter}.md"), encoding="utf-8").read()
    items = {str(it["id"]): it for it in M.load_split(SPLIT_DIR, "val")}
    miss = [i for i in target if i not in items]
    if miss:
        print(f"  ⚠ {len(miss)} 题不在 val split: {miss[:5]}")
    target = [i for i in target if i in items]

    out = {}
    if target:
        _res = M.eval_retention([items[i] for i in target], skill, s0,
                                stage=f"p1b_rollback_t{args.iter}", infra_retries=args.infra_retries)
        cab = _res.get("cand_by_id", {})
        for i in target:
            r = cab.get(i, {})
            out[i] = {"agent_ok": bool(r.get("agent_ok")), "pass_rate": r.get("pass_rate"),
                      "hard": int(bool(r.get("hard"))) if r.get("agent_ok") else 0}
        n_ok = sum(1 for v in out.values() if v["agent_ok"])
        n_pass = sum(1 for v in out.values() if v["agent_ok"] and v["hard"] == 1)
        n_fail = sum(1 for v in out.values() if v["agent_ok"] and v["hard"] == 0)
        b, c, p = _mcnemar(s0, out)
        print(f"  复核后: agent_ok={n_ok}/{len(target)}  preserved={b}  regress={c}  "
              f"McNemar(b={b},c={c}) p={p:.3g}")

    dst = args.out or os.path.join(run_dir, f"p1b_rollback_iter{args.iter}.json")
    json.dump({"run_dir": os.path.relpath(run_dir, ROOT), "iter": args.iter, "n": len(target),
               "results": out}, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[out] {dst}")


if __name__ == "__main__":
    main()
