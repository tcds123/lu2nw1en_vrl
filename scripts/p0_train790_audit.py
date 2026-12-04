#!/usr/bin/env python3
"""P0-3 扩容: train[80:790] 新增 710 道契约审计 (0 API).

capped train = full train 的前 80 道 (已验证 prefix), 前 80 道已在
contract_train_rerun.json (RULES_HASH=18e81c722f504a1e) 下审计过。
本脚本只审计新增的 710 道, 输出独立文件, 不改写任何历史产物。

输出:
  contract_train_new710.json   — 逐题契约记录 (与 contract_train_rerun.json 同 schema)
  new710_summary.json          — 汇总 + 需从失败池排除的题单

统车口径: 先审计新增 710 道, 再把 rerun 的 80 道记录合并得到 790 全量汇总。
"""
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "code"))
sys.path.insert(0, SE)
import appsplus_contract_oracle as O  # noqa: E402

FULL_TRAIN = ("/data/zhuldz/lunwen/rl/train/verl1/outputs/crossmodel_baseline/"
              "appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42/train/items.json")
CAPPED_N = 80
OUT = os.path.join(ROOT, "outputs/rq3/p0_2_contract")


def run_one(it):
    try:
        return O.check_item(it)
    except Exception as e:  # 单题异常不得中断整批; 显式记录而非吞成 pass
        return {"id": str(it["id"]), "error": repr(e)[:300], "defects": ["oracle_exception"]}


def main():
    d = json.load(open(FULL_TRAIN, encoding="utf-8"))
    items = list(d.values()) if isinstance(d, dict) else d
    assert len(items) == 790, len(items)
    capped = json.load(open("/data/zhuldz/skillopt/data/appsplus_capped_seed42/train/items.json",
                            encoding="utf-8"))
    capped_ids = [str(it["id"]) for it in capped]
    assert [str(it["id"]) for it in items[:CAPPED_N]] == capped_ids, "capped 不是 full train 前缀"
    new = items[CAPPED_N:]

    t0 = time.time()
    nproc = max(1, min(32, os.cpu_count() or 1))
    with mp.Pool(nproc) as pool:
        recs = [r for r in pool.imap(run_one, new, chunksize=8)]
    print(f"audited {len(recs)} new train items in {time.time()-t0:.0f}s ({nproc} procs)", flush=True)

    p = os.path.join(OUT, "contract_train_new710.json")
    json.dump(recs, open(p, "w", encoding="utf-8"), ensure_ascii=False)

    old = json.load(open(os.path.join(OUT, "contract_train_rerun.json"), encoding="utf-8"))
    old_ids = {str(r["id"]) for r in old}
    assert old_ids == set(capped_ids), "rerun 记录与 capped 80 不一致"
    merged = old + recs
    s790 = O.summarise(merged)
    s710 = O.summarise(recs)

    # 失败池排除口径: 参考解 (加题面入口守卫后) 仍不能全过 ⟹ 题本身有问题,
    # 不是模型失败。entry_guard_rescues = 保存形态缺陷, 参考解修复后可过, 不排除。
    def bad_ids(rs):
        out = []
        for r in rs:
            n = r.get("n_pairs") or 0
            full_g = r.get("oracle_pass_guarded")
            if "oracle_exception" in r.get("defects", []):
                out.append(str(r["id"]))
            elif n and full_g is not None and full_g < n:
                out.append(str(r["id"]))
        return out

    items_by_id = {str(it["id"]): it for it in items}
    bad = bad_ids(merged)
    from collections import Counter

    summary = {
        "rules_note": "check_item 来自 appsplus_contract_oracle, 与 contract_*_rerun.json 同口径 "
                      "(RULES_HASH=18e81c722f504a1e)",
        "full_train_n": len(items), "capped_prefix_n": CAPPED_N, "new_n": len(recs),
        "new710": s710, "merged790": s790,
        "fail_pool_exclude_n": len(bad),
        "fail_pool_exclude_ids": bad,
        "difficulty_790": dict(Counter(items_by_id[i].get("difficulty") for i in items_by_id).most_common()),
    }
    json.dump(summary, open(os.path.join(OUT, "new710_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("new_n", "fail_pool_exclude_n")}, ensure_ascii=False))
    print("new710 :", json.dumps(s710, ensure_ascii=False))
    print("merged790:", json.dumps(s790, ensure_ascii=False))


if __name__ == "__main__":
    main()
