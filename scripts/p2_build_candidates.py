#!/usr/bin/env python3
"""P2 候选多样性 — 从 S₀-fail 训练池在同父本 S₀ 上**各产 1 个候选** (纯 S→候选, 不蒸馏, 不合成)。

动机 (memory/p2-candidate-diversity-20261214.md): 单次 evolution 的 4 候选 (valc2) 高度冗余
(两两 Jaccard 0.28, 独特贡献 3-10 题)。本 builder 把 "候选多样性" 直接放到**候选层**: 对同一训练池,
用 N 个**不同**演化视角 (完整重合成 vs 增量补丁 × 不同种子批次/经验上限) 各产 1 个候选,
产出候选集 = {C1..CN}, 一次性在 val 上**各评一次** (P2 付费验证)。

口径:
  - 仅 Train 池 (S₀-fail, 断路器干净310?), 仅 val 评测; 绝不碰 test。
  - 同父本 S₀ (initial.md), 同训练池, 同 g=4, 同预算量级 (每候选 ≈ 1 轮 evolution)。
  - 不做 oracle 组合: 评测后按固定规则 (rescue 优先 / 回归不升) 选, 不是逐题拼最优。
  - 与 A_resguard 正交: 多样性改的是**候选来源**, 门控仍是 A_resguard 对候选集做裁决。

key 从 configs/models_aimp.local.yaml 读 deepseek-v4-pro, 仅入内存, 不打印/不落盘。

用法:
  python scripts/p2_build_candidates.py --out_dir outputs/rq3/p2_diversity_20261214 \
      [--train_n 70] [--g 4] [--num_exp 3] [--max_pool 12]
"""
import argparse
import json
import os
import sys

import yaml

ROOT = "/data/zhuldz/lunwen"
EVO = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, ROOT)
sys.path.insert(0, EVO)

import tf_skill_optimizer_appsplus as M  # noqa: E402

PRO_BASE_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
SPLIT_DIR = os.path.join(ROOT, "data/appsplus_seed42_boltonsplit")
TRAIN_CACHE = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_20261203/train_s0_cache.json")
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"

# N 个彼此不同的演化视角 (每项 = 一个候选的配方)。同预算 (仍 num_exp/max_pool/g 相同), 差异仅在
# "从哪里重写 + 用哪个种子批次" → 产出语义不同的候选, 提高失败机制覆盖。
RECIPES = [
    {"name": "C1_full_seed42", "v2": False, "offset": 0, "note": "完整重合成 (现行默认), 池起始=0"},
    {"name": "C2_full_seed43", "v2": False, "offset": 7, "note": "完整重合成, 训练批次错位 (覆盖池不同段)"},
    {"name": "C3_v2_anchored", "v2": True, "offset": 13, "note": "v2 证据锚定蒸馏 (fail_reason 锚点), 池起始=13"},
    {"name": "C4_v2_seed44",   "v2": True, "offset": 21, "note": "v2 证据锚定 + 批次错位"},
]


def _inject_pro():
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


def _build_one(recipe, fail_items, s0, s0_skill, train_cache, args):
    """同父本 S₀ 上跑一轮 evolution → 1 个候选 skill。覆盖式轮换取批次后按 recipe.offset 错位。"""
    n = len(fail_items)
    take = min(args.train_n, n)
    start = recipe["offset"] % n
    batch = [fail_items[(start + k) % n] for k in range(take)]
    all_exp = []
    for item in batch:
        qid, variants = M.rollout_group(
            item, s0_skill, "", train_cache.get(str(item["id"]), {}).get("pass_rate", 0.0),
            args.g, [0.7 + 0.1 * (i % 3) for i in range(args.g)])
        best_d = max(v["delta"] for v in variants)
        exp = M.distill_experiences(str(item["question"]), variants, num_exp=args.num_exp, v2=recipe["v2"])
        all_exp.append(exp)
        print(f"    [{recipe['name']}] {qid} best_delta={best_d:+.3f}", flush=True)
    pool = M.merge_experiences(all_exp, "", max_exp=args.max_pool, v2=recipe["v2"])
    cand = M.compose_global_skill(s0, pool, v2=recipe["v2"], current_skill=(s0 if recipe["v2"] else None))
    return cand, pool, batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_n", type=int, default=70)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--num_exp", type=int, default=3)
    ap.add_argument("--max_pool", type=int, default=12)
    ap.add_argument("--recipes", default="0,1,2,3", help="要跑的 RECIPES 下标 (逗号分隔); 默认全部")
    args = ap.parse_args()

    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    chosen = [RECIPES[int(i)] for i in args.recipes.split(",") if i.strip()]

    train_cache = json.load(open(TRAIN_CACHE, encoding="utf-8"))
    # S₀-fail 池 (与生产同口径: agent_ok & pass_rate 数值 & <1)
    fail_items = [it for it in M.load_split(SPLIT_DIR, "train")
                  if (lambda r: r and r.get("agent_ok") is True
                      and isinstance(r.get("pass_rate"), (int, float)) and 0 <= r["pass_rate"] < 1)(
                      train_cache.get(str(it["id"])))]
    s0_skill = open(S0_SKILL, encoding="utf-8").read()
    print(f"[P2 build] S₀-fail 训练池={len(fail_items)} recipes={[r['name'] for r in chosen]} "
          f"train_n={args.train_n} g={args.g} (每候选≈1 轮 evolution)", flush=True)

    _inject_pro()
    manifest = {"out_dir": os.path.relpath(out_dir, ROOT), "train_n": args.train_n, "g": args.g,
                "num_exp": args.num_exp, "max_pool": args.max_pool, "pool": len(fail_items),
                "candidates": []}
    for recipe in chosen:
        print(f"\n{'='*50}\n[P2] 构建 {recipe['name']} — {recipe['note']}\n{'='*50}", flush=True)
        cand, pool, batch = _build_one(recipe, fail_items, s0_skill, s0_skill, train_cache, args)
        fp = os.path.join(out_dir, f"{recipe['name']}.md")
        open(fp, "w", encoding="utf-8").write(cand)
        manifest["candidates"].append({"name": recipe["name"], "recipe": recipe,
                                       "chars": len(cand), "delta_vs_s0": len(cand) - len(s0_skill),
                                       "batch_ids": [str(it["id"]) for it in batch], "file": os.path.basename(fp)})
        print(f"  → {fp} ({len(cand)} chars, Δ vs S₀={len(cand)-len(s0_skill):+d})", flush=True)
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[P2 build] 完成 {len(manifest['candidates'])} 候选 → {out_dir}/manifest.json")


if __name__ == "__main__":
    main()
