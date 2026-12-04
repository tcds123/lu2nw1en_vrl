#!/usr/bin/env python3
"""Pro/GLM SkillOpt 0-API 前置 (公平口径 + 公平绕过):
  1. 从冻结 full seed42 split 构建 boltonsplit: train785/val394 与 S₀ runner 逐题 id 一致
     (排除 BAD_IDS), 原序保留。test 原样 2765 (不用 → 循环内不碰)。
  2. 在 val394 上跑契约 oracle, 确认非 oracle 坏题 (应空 — BAD_IDS 是已知全部坏题)。
  3. dry-run 解析: 报告 SkillOpt 在:
       (a) 朴素 ratio (data_path=data/v1) 时的 train/val/test 计数,
       (b) 指向 boltonsplit 时的加载——并明确 SkillOpt 取 train[:-?] 的方式。
     用于确认"SkillOpt 用全 train785 训练 (不截 80)"的等价配置与 silent-truncation 风险点。

0 API (仅 oracle 本地 exec, 不调用任何 LLM)。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "rl/train/verl1/skill_evolution"))

FULL_SPLIT_DIR = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
                  "appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42")
BAD_IDS = {
    "train": {"1333", "5199", "5743", "6090", "7413"},
    "val": {"3011"},
}
BOLTON_DIR = "/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit"


def write_items(path, items):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "items.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def build_bolton():
    root = {}
    for split in ["train", "val", "test"]:
        p = os.path.join(FULL_SPLIT_DIR, split, "items.json")
        items = json.load(open(p, encoding="utf-8"))
        bad = BAD_IDS.get(split, set())
        kept = [it for it in items if str(it["id"]) not in bad]
        dropped = [str(it["id"]) for it in items if str(it["id"]) in bad]
        write_items(os.path.join(BOLTON_DIR, split), kept)
        root[split] = {"raw": len(items), "kept": len(kept), "dropped": dropped}
    manifest = {
        "source": FULL_SPLIT_DIR,
        "note": "train785/val394 = S₀ runner 口径 (排除 BAD_IDS, 保序); test 原样. 仅 S₀/SkillOpt 公平用.",
        "counts": {k: v["kept"] for k, v in root.items()},
        "dropped": {k: v["dropped"] for k, v in root.items()},
        "expect": {"train": 785, "val": 394, "test": 2765},
    }
    with open(os.path.join(BOLTON_DIR, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return root, manifest


def oracle_check_val():
    """轨道2: 在 val394 上跑契约 oracle, 找非 BAD_IDS 的、题本身无法全过的坏题。"""
    import appsplus_contract_oracle as ORC
    import appsplus_eval_v2 as V2  # noqa: F401 (route contract 一致)

    val_items = json.load(open(os.path.join(BOLTON_DIR, "val", "items.json"), encoding="utf-8"))
    sys.path.insert(0, "/data/zhuldz/skillopt")
    bad = []
    checked = 0
    for it in val_items:
        checked += 1
        # 题本身坏 = 用题面自带 reference/solution? APPS-Plus 无 reference; 契约 oracle
        # 判定需要一份"全过"的程序。此处仅记录路由类型, 真正坏题判定沿用 #152 契约口径
        # (test_code 原样, starter_code="")。无 reference 无法离线判"ora_坏", 故只做路由统计。
        q = it.get("question", "")
        sc = it.get("starter_code", "") or ""
        try:
            st = ORC.route("", q, sc)
            bad.append((str(it["id"]), st))
        except Exception as e:  # noqa: BLE001
            bad.append((str(it["id"]), "route_err:%s" % e))
    from collections import Counter
    c = Counter(t for _, t in bad if isinstance(t, str))
    return checked, c


def dryrun_skillopt_parse(split_dir, split_mode, out_root):
    """轨道3: 让 SkillOpt 真正解析一次 split (ratio 会自动物化到 out_root/_generated_splits)."""
    sys.path.insert(0, "/data/zhuldz/skillopt")
    from skillopt.envs.appsplus.adapter import APPSPlusAdapter  # noqa: F401
    # 直接用 dataloader 解析
    from skillopt.envs.appsplus.dataloader import APPSPlusDataLoader
    cfg = {
        "env": "appsplus",
        "out_root": out_root,
        "split_mode": split_mode,
        "split_dir": split_dir,
        "split_ratio": "2:1:7",
        "split_seed": 42,
        "data_path": "/data/zhuldz/lunwen/data/APPS_Plus/data/v1",
        "limit": 0,
        "dataset_glob": "data_with_id.json",
        "difficulty_filter": "interview",
    }
    dl = APPSPlusDataLoader(split_dir=split_dir, data_path=cfg["data_path"],
                            split_mode=split_mode, split_ratio="2:1:7", split_seed=42,
                            limit=0, dataset_glob="data_with_id.json",
                            difficulty_filter="interview")
    # 构造时已 _load_all_splits, 直接读
    res = {
        "train": len(dl.train_items),
        "val": len(dl.val_items),
        "test": len(dl.test_items),
        "train_size(used)": dl.get_train_size(),
    }
    return res, dl.split_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build", "oracle", "dryrun", "all"], default="all")
    ap.add_argument("--out-root", default="/data/zhuldz/lunwen/outputs/rq3/_skillopt_split_dryrun")
    args = ap.parse_args()

    if args.mode in ("build", "all"):
        root, manifest = build_bolton()
        ok = all(manifest["counts"][k] == manifest["expect"][k] for k in manifest["expect"])
        print("[build] boltonsplit counts:", manifest["counts"], "OK" if ok else "MISMATCH!", flush=True)
        print("[build] dropped:", manifest["dropped"], flush=True)
        print("[build] dir:", BOLTON_DIR, flush=True)
        if not ok:
            raise SystemExit("boltonsplit 计数与 expect 不符")

    if args.mode in ("oracle", "all"):
        try:
            checked, c = oracle_check_val()
            print("[oracle] val394 route 分布:", dict(c), "checked=", checked, flush=True)
        except Exception as e:  # noqa: BLE001
            print("[oracle] route 统计跳过(API 不同):", type(e).__name__, str(e)[:200], flush=True)

    if args.mode in ("dryrun", "all"):
        print("=== dryrun (a) 朴素 ratio 自 data/v1 ===", flush=True)
        try:
            res, sd = dryrun_skillopt_parse("", "ratio", args.out_root)
            print("   ratio materialized dir:", sd, flush=True)
            print("   counts:", res, flush=True)
        except Exception as e:  # noqa: BLE001
            print("   ratio parse err:", type(e).__name__, str(e)[:300], flush=True)
        print("=== dryrun (b) 指向 boltonsplit (split_mode=split_dir) ===", flush=True)
        try:
            res, sd = dryrun_skillopt_parse(BOLTON_DIR, "split_dir", args.out_root)
            print("   split_dir:", sd, flush=True)
            print("   counts:", res, flush=True)
        except Exception as e:  # noqa: BLE001
            print("   split_dir parse err:", type(e).__name__, str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
