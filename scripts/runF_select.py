#!/usr/bin/env python3
"""Run F 终局历史择优 (§7) — 用**合法选择集 select71** 重评候选, 选 Best Checkpoint.

严禁使用 test106 排序。候选集 (≤6, 优先):
  1) 原始 S0   2) 本次起点   3) Last Global   4) 最近不同 Global Checkpoint
  5) 最多 2 个合法 Local Checkpoint (跨 facet)
用统一 select71 / k / 同模型 eval_paired vs S0, 按平均 Pass Rate 选 best。
平局 → 优先 Last Global, 再按固定节点顺序。

用法:
  python runF_select.py --tree-root outputs/runF_evolution_tree --run-id runF_xxx \
     --candidates skill:68571cb2a6,skill:0c05cbd8a8,n00030_xxxx,n00035_yyyy \
     --last-global n00035_yyyy --eval_k 3 --out outputs/runF_select_xxx
"""
import argparse, json, os, sys

LUNWEN = "/data/zhuldz/lunwen"
SE = os.path.join(LUNWEN, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "runf_lib"))
sys.path.insert(0, SE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree-root", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--candidates", required=True, help="逗号分隔 node refs (顺序=平局次序)")
    ap.add_argument("--last-global", default=None)
    ap.add_argument("--eval_k", type=int, default=3)
    ap.add_argument("--s0", default=None)
    ap.add_argument("--s0_cache", default=None)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import os as _os
    if not _os.environ.get("QWEN_CHAT_API_KEY"):
        import yaml
        args_k = yaml.safe_load(open(os.path.join(LUNWEN, "configs/models_aimp.local.yaml")))
        _os.environ["QWEN_CHAT_API_KEY"] = args_k["providers"]["deepseek-v3.2"]["api_key"]
    _os.environ.setdefault("QWEN_CHAT_BASE_URL", "https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1")
    _os.environ.setdefault("QWEN_CHAT_MODEL", "/model/DeepSeek-V3.2")
    _os.environ.setdefault("QWEN_CHAT_AIGC_USER", "zhuldz")
    _os.environ.setdefault("QWEN_CHAT_MAX_TOKENS", "4096")
    _os.environ.setdefault("QWEN_CHAT_TEMPERATURE", "0.0")
    _os.environ.setdefault("QWEN_CHAT_ENABLE_THINKING", "false")

    from evolution_tree import EvolutionTree, skill_hash
    from tf_global_v2_math import (eval_paired, bootstrap_ci_lower, load_split,
                                   is_meta_item, load_s0_cache_with_manifest, EVAL_TEMP)

    et = EvolutionTree(args.tree_root, run_id=args.run_id, branch_id="select")
    S0 = args.s0 or "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
    s0_text = open(S0, encoding="utf-8").read().strip()
    split_dir = args.split_dir or "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    train_items = load_split(split_dir, "train", shuffle_seed=0)
    val_items = load_split(split_dir, "val", shuffle_seed=0)
    select_items = train_items + val_items          # select71
    assert len(select_items) == 71, len(select_items)

    os.makedirs(args.out, exist_ok=True)
    refs = [r.strip() for r in args.candidates.split(",") if r.strip()]
    # 去重 (按 node_id), 保序
    node_ids, seen = [], set()
    for r in refs:
        nid = et.resolve(r)
        if nid not in seen:
            node_ids.append(nid); seen.add(nid)
    last_global = et.resolve(args.last_global) if args.last_global else None

    results = {}
    per_item = {}
    for nid in node_ids:
        sk = et.get_skill(nid)
        mp, md, n, pi, _ = eval_paired(select_items, sk, s0_text, stage=f"sel_{nid}", k=args.eval_k)
        results[nid] = {"hash": skill_hash(sk), "mean_pass": mp, "delta_vs_S0": md, "n": n}
        per_item[nid] = pi
        print(f"  {nid} {skill_hash(sk)}: select mean_pass={mp:.4f} delta={md:+.4f} n={n}", flush=True)

    # 选 best: 按 mean_pass 降序; 平局优先 last_global, 再按输入顺序
    order = {nid: i for i, nid in enumerate(node_ids)}
    ranked = sorted(node_ids, key=lambda nid: (-results[nid]["mean_pass"],
                                              0 if nid == last_global else 1, order[nid]))
    best = ranked[0]
    ci = bootstrap_ci_lower(per_item[best])

    out = {"protocol": "select71, k=%d, eval_paired vs S0; NOT test106" % args.eval_k,
           "candidates": node_ids, "last_global": last_global,
           "results": results, "ranked": ranked, "best_checkpoint": best,
           "best_ci_lower_vs_S0": round(ci, 6),
           "test106_used": False}
    json.dump(out, open(os.path.join(args.out, "select_results.json"), "w"), ensure_ascii=False, indent=2)
    print(f"\nBEST CHECKPOINT = {best} (select mean_pass={results[best]['mean_pass']:.4f}; "
          f"tie->last_global={last_global})")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
