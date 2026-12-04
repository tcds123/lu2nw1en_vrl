#!/usr/bin/env python3
"""P0-2 回归夹具执行 (0 API): 在"题目本身有效"的题上跑正例 + 变异反例。

正例 = raw_solution (+ 入口守卫), 必须全过; 反例 = 变异体, 必须至少一对待测失败。
题本身无效 (guarded fail / hard defect) 的题不做夹具, 不计入统计。
"""
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "code"))
sys.path.insert(0, SE)
import appsplus_contract_oracle as O  # noqa: E402

OUT = os.path.join(ROOT, "outputs/rq3/p0_2_contract/fixtures")


def main(split, limit=None):
    d = json.load(open(f"/data/zhuldz/skillopt/data/appsplus_capped_seed42/{split}/items.json",
                       encoding="utf-8"))
    items = list(d.values()) if isinstance(d, dict) else d
    # 必须读修过 _run_killed (issue #28l) 之后的重跑结果: 老 contract_*.json 是 buggy 版本,
    # 里面 stdin 题一律 oracle_pass=0 → make_fixture 全跳过。
    path = os.path.join(ROOT, f"outputs/rq3/p0_2_contract/contract_{split}_rerun.json")
    recs = {str(r["id"]): r for r in json.load(open(path, encoding="utf-8"))}
    if limit:
        items = items[:limit]
    os.makedirs(OUT, exist_ok=True)
    res, skipped = [], 0
    import time as _t
    t0 = _t.time()
    for k, it in enumerate(items):
        rec = recs.get(str(it["id"]))
        fx = O.make_fixture(it, rec) if rec else None
        if fx is None:
            skipped += 1
            continue
        if k and k % 50 == 0:
            print(f"[{split}] {k}/{len(items)} elapsed {_t.time()-t0:.0f}s "
                  f"harness_ok {sum(1 for r in res if r.get('harness_ok'))}/{len(res)}", flush=True)
        try:
            res.append(O.run_fixture(it, fx))
        except Exception as e:
            res.append({"id": str(it["id"]), "error": repr(e)[:200], "fixture_ok": False})
    n = len(res)
    summary = {"split": split, "n_fixture": n, "n_skipped_invalid_item": skipped,
               "n_positive_ok": sum(1 for r in res if r.get("positive_ok")),
               "n_harness_ok": sum(1 for r in res if r.get("harness_ok")),
               "n_positive_pass_but_no_negative_rejected": sum(1 for r in res if r.get("positive_ok") and not r.get("harness_ok")),
               "neg_reject_rate_by_mutation": {f'{n}|{"rejected" if ok else "survived"}': v for (n, ok), v in __import__("collections").Counter((x["name"], x["rejected"]) for r in res for x in r.get("negatives", [])).items()},
               "failing_ids": [r["id"] for r in res if not r.get("harness_ok")][:50]}
    with open(os.path.join(OUT, f"fixtures_{split}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": {k: (dict(v) if hasattr(v, "most_common") else v) for k, v in summary.items()}, "detail": res}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val",
         int(sys.argv[2]) if len(sys.argv) > 2 else None)
