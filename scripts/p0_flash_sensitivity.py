#!/usr/bin/env python3
"""P0-1 Flash 历史完整性复核 — 配对敏感性分析 (0 API).

输入 (只读):
  - Flash Arm1 / S₀ 全量 test 评测结果 (含 model response 与截断后 test_code)
  - 契约 oracle 审计 (contract_test.json) + 参考解差分复现 (replay_test.json)
输出:
  - outputs/rq3/p0_1_flash/sensitivity.json: 不同缺陷排除口径下的 2x2 / 配对差 / McNemar

口径 (事先声明, 结果一并报告, 不择优):
  none          : 全部 2765 (原始结果, 应复现 +74 / +2.68pp)
  guarded_fail  : 排除"带入口守卫仍不通过的参考解题" (题目存疑, 保守口径)
  route_flip    : 排除"legacy 分派与契约路由结论不同"的题 (路由确证受影响)
  defect_union  : 两口径并集
不重跑模型: 仅在已有 response 上重判分 (重判分 ≠ 真实重评)。若某题无 response 落盘 → 标记不可还原。
"""
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, SE)
sys.path.insert(0, os.path.join(SE, "code"))

from json2parquet_skillopt import truncate_test_code  # noqa: E402
import appsplus_eval_runner as R  # noqa: E402

OUT = os.path.join(ROOT, "outputs/rq3/p0_1_flash")
CONTRACT = os.path.join(ROOT, "outputs/rq3/p0_2_contract")


def load_items():
    p = "/data/zhuldz/skillopt/data/appsplus_capped_seed42/test/items.json"
    d = json.load(open(p, encoding="utf-8"))
    return list(d.values()) if isinstance(d, dict) else d


def as_items(obj):
    return list(obj.values()) if isinstance(obj, dict) else obj


def mcnemar_exact(b, c):
    """双侧精确 McNemar。"""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(ids, s0, arm):
    ids = [i for i in ids if i in s0 and i in arm]
    b = sum(1 for i in ids if s0[i] == 0 and arm[i] == 1)   # rescued
    c = sum(1 for i in ids if s0[i] == 1 and arm[i] == 0)   # regressed
    n = len(ids)
    a1 = sum(arm[i] for i in ids)
    a0 = sum(s0[i] for i in ids)
    return {"n": n, "s0_pass": a0, "arm_pass": a1, "delta_n": a1 - a0,
            "delta_pp": round(100 * (a1 - a0) / max(1, n), 3),
            "rescued": b, "regressed": c, "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}"),
            "p1_rescue_share": round(b / max(1, b + c), 4)}


ARM1 = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/"
                          "tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json")
BL = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/"
                        "phase3b-static-baseline-2765-20261120/run_20261120_030416_full")


def abs_paths(*ps):
    return [os.path.join(ROOT, p) for p in ps]


def load_all():
    """Arm1 / S₀ / SkillOpt 逐题 hard + agent_ok。chunk 里只有 response_chars, 无原始 response。"""
    import glob
    arm = {str(r["id"]): r for r in as_items(json.load(open(ARM1, encoding="utf-8")))}
    s0, sk = {}, {}
    for fp in sorted(glob.glob(os.path.join(BL, "chunks", "chunk_*.json"))):
        c = json.load(open(fp, encoding="utf-8"))
        for qid, r in (c.get("s0") or {}).items():
            s0[str(qid)] = r
        for qid, r in (c.get("skillopt") or {}).items():
            sk[str(qid)] = r
    return arm, s0, sk


def bits(rs, ids):
    """逐题 hard, 只取 agent_ok=True (infra 失败按缺失处理, 不当作 0 分计入)。"""
    return {i: int(bool(rs[i]["hard"])) for i in ids if i in rs and rs[i].get("agent_ok") is True}


def main():
    os.makedirs(OUT, exist_ok=True)
    arm, s0, sk = load_all()
    oracle = {r["id"]: r for r in json.load(open(os.path.join(CONTRACT, "contract_test.json")))}
    rp = os.path.join(CONTRACT, "replay_test.json")
    replay = ({r["id"]: r for r in json.load(open(rp, encoding="utf-8"))} if os.path.exists(rp)
              else {})  # replay_test 未生成时 route_flip 为空集, 结果中会显式标注

    all_ids = sorted(set(s0) & set(arm), key=int)
    # ---- 缺陷集合 (逐题可核验, 不从模型结果反推) ----
    route_flip = {i for i in all_ids if replay.get(i, {}).get("legacy", {}).get("hard")
                  != replay.get(i, {}).get("v2", {}).get("hard")}
    # 参考解本身在该题上无法全量通过 (守卫后仍 fail) → 题目/期望输出存疑
    ref_bad = {i for i, r in oracle.items()
               if r.get("task_type") == "stdin" and r.get("oracle_pass") != 1.0}

    sets = {"none": [],
            "route_flip": sorted(route_flip & set(all_ids)),
            "ref_bad": sorted(ref_bad & set(all_ids)),
            "defect_union": sorted((route_flip | ref_bad) & set(all_ids))}

    rep = {"inputs": {"arm1": ARM1, "baseline": BL,
                      "n_common": len(all_ids),
                      "n_arm_agent_ok": sum(1 for i in all_ids if arm[i].get("agent_ok") is True),
                      "n_s0_agent_ok": sum(1 for i in all_ids if s0[i].get("agent_ok") is True),
                      "response_persisted": "chunks 仅存 response_chars, 无原始 response → 历史 response 不可还原"},
           "defect_sets": {k: {"n": len(v), "ids": v[:50]} for k, v in sets.items()},
           "sensitivity": {}}
    a_bit, s_bit, k_bit = bits(arm, all_ids), bits(s0, all_ids), bits(sk, all_ids)
    for name, excl in sets.items():
        ids = [i for i in all_ids if i not in set(excl)]
        rep["sensitivity"][f"arm1_vs_s0|{name}"] = paired(ids, s_bit, a_bit)
        rep["sensitivity"][f"arm1_vs_skillopt|{name}"] = paired(ids, k_bit, a_bit)
    # 275 救回 / 201 回归 与缺陷集合的重叠
    rescued = [i for i in all_ids if s_bit.get(i) == 0 and a_bit.get(i) == 1]
    regressed = [i for i in all_ids if s_bit.get(i) == 1 and a_bit.get(i) == 0]
    rep["overlap"] = {
        "n_rescued": len(rescued), "n_regressed": len(regressed),
        "rescued_in_route_flip": len(set(rescued) & route_flip),
        "regressed_in_route_flip": len(set(regressed) & route_flip),
        "rescued_in_ref_bad": len(set(rescued) & ref_bad),
        "regressed_in_ref_bad": len(set(regressed) & ref_bad),
        "rescued_ids_route_flip": sorted(set(rescued) & route_flip, key=int),
        "regressed_ids_route_flip": sorted(set(regressed) & route_flip, key=int),
        "rescued_ids_ref_bad": sorted(set(rescued) & ref_bad, key=int),
        "regressed_ids_ref_bad": sorted(set(regressed) & ref_bad, key=int),
    }
    with open(os.path.join(OUT, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("inputs", "overlap")}, ensure_ascii=False, indent=1))
    for k, v in rep["sensitivity"].items():
        print(k, {kk: v[kk] for kk in ("n", "s0_pass", "arm_pass", "delta_pp", "rescued",
                                       "regressed", "p1_rescue_share", "mcnemar_p")})
    print({k: v["n"] for k, v in rep["defect_sets"].items()})


def find_results(*needles):
    """在 outputs/ 下按名字碎片找候选结果文件 (不硬编码路径, 便于复用)。"""
    hits = []
    for base, _, files in os.walk(os.path.join(ROOT, "outputs")):
        for fn in files:
            if fn.endswith(".json") and all(n in fn for n in needles):
                hits.append(os.path.join(base, fn))
    return sorted(hits)




if __name__ == "__main__":
    main()
