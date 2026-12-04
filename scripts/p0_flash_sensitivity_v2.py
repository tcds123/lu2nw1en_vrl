#!/usr/bin/env python3
"""P0-1 补充敏感性 (0 API): Val100 路由错判对 evaluator 结论的影响.

背景: Val100 离线重判发现 7 道 fn-call 题在旧路由下被判 fail、v2 契约下 pass (全部 old 0→new 1)。
这些题若出现在 test, 修复后会【两侧同时】改判, 对 Arm1−S₀ 的期望 delta 不产生偏移;
但会让绝对通过率整体上移。本脚本把两种口径写清楚, 不择优。
"""
import json
import os
import sys
from collections import Counter

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "code"))
sys.path.insert(0, SE)

from json2parquet_skillopt import truncate_test_code  # noqa: E402
import appsplus_eval_runner as R  # noqa: E402

OUT = os.path.join(ROOT, "outputs/rq3/p0_1_flash")
VAL = "/data/zhuldz/skillopt/data/appsplus_capped_seed42/val/items.json"
ARM1 = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/"
                          "tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json")
BL = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/"
                        "phase3b-static-baseline-2765-20261120/run_20261120_030416_full")


def main():
    items = {str(i["id"]): i for i in json.load(open(VAL, encoding="utf-8"))}
    o = {str(r["id"]): r for r in json.load(open(os.path.join(
        ROOT, "outputs/rq3/p0_2_contract/contract_test.json"), encoding="utf-8"))}
    audit = json.load(open(os.path.join(OUT, "flash_audit.json"), encoding="utf-8"))
    flips = audit["B_val100_rejudge"]["flips"]
    # 对每道 flip 题: 旧路由是否走 fn-call / v2 是否走 fn-call
    rows = []
    for f in flips:
        it = items[f["id"]]
        tc = truncate_test_code(it["test_code"])
        import ast
        si = json.loads(tc)["stdin"][0]
        try:
            legacy = isinstance(ast.literal_eval(si), list)
        except Exception:
            legacy = False
        rows.append({"id": f["id"], "legacy_dispatched_fncall": legacy, "v2_route": f["route"],
                     "old_hard": f["old"], "new_hard": f["new"]})
    counts = Counter((r["legacy_dispatched_fncall"], r["v2_route"], r["old_hard"], r["new_hard"])
                     for r in rows)
    # test 集里同类题 (旧路由 fncall, v2 stdin) 的比例 → 仅供参考, 不作为 delta 修正
    te = Counter((r.get("task_type"), r.get("route_evidence", "")[:30]) for r in o.values())
    rep = {"val100_flip_rows": rows, "val100_flip_counter": {str(k): v for k, v in counts.items()},
           "interpretation": {
               "A_expectation": "修复只改出错分支; 若同一道题在 S₀ 与 Arm1 上都会因此改判, delta 期望不变, 绝对值上移",
               "B_exclusion": "保守: 排除路由可疑题后重算配对 (见 flash_audit.json CD_test2765.sensitivity.defect_union)",
               "C_not_done": "无法用模型历史 response 对 test 上 275/201 做真实重评 (response 未落盘), 标记不可还原"},
           "test_route_evidence_top": {str(k): v for k, v in te.most_common(8)}}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sensitivity_v2.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
