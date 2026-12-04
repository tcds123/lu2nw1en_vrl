#!/usr/bin/env python3
"""生成正式 Test 阶段的 S₀ cache 文件 (0 API, 不改已评测行)。

来源 (用户裁决 B: 停止补跑, 以现有有效结果定稿):
  - outputs/rq3/deepseek-v4-pro/test_s0_cache.json  = 2694 题已评测 (全部 agent_ok=True, 数值 pass_rate>=0)
  - test_s0_finalized.json 的 undetermined_ids (71) = HTTP 500 基础设施异常导致的未决题 (不计 hard=0)
合成为 **2765 行** cache (dict by id):
  - 2694 已评测行: 原样保留 (仅补 evaluator_version 字段, 不改 hard/soft/pass_rate)
  - 71 未决行: 占位 {agent_ok:False, hard:0, soft:-3.0, pass_rate:-3.0,
                     evaluator_version:'undetermined_placeholder'} —— 下游按 agent_ok==True 且
              pass_rate 数值过滤时自然排除; 满足 #123 守卫 len==2765 与逐 item 覆盖。
断言: 输出行数 == manifest test 数 (2765); 已评测行集合 == 源 cache keys (不增不减)。

用法:
  python scripts/prep_xmodel_test_s0cache.py            # 写出
  python scripts/prep_xmodel_test_s0cache.py --check    # 只校验, 不写
"""
import argparse
import json
import os

ROOT = "/data/zhuldz/lunwen"
SRC_CACHE = os.path.join(ROOT, "outputs/rq3/deepseek-v4-pro/test_s0_cache.json")
FINALIZED = os.path.join(ROOT, "outputs/rq3/deepseek-v4-pro/test_s0_finalized.json")
SPLIT_DIR = os.path.join(ROOT, "data/appsplus_seed42_boltonsplit")
OUT = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_20261203/pro_test_s0_cache.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only validate, do not write")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    src = json.load(open(SRC_CACHE, encoding="utf-8"))            # dict by id
    fin = json.load(open(FINALIZED, encoding="utf-8"))
    undetermined = {str(x) for x in fin["undetermined_ids"]}
    manifest = json.load(open(os.path.join(SPLIT_DIR, "split_manifest.json"), encoding="utf-8"))
    n_test = int(manifest["counts"]["test"])

    # 源已评测行全部合法 (agent_ok True + 数值 pass_rate>=0); 仅补 evaluator_version
    graded = {}
    for sid, r in src.items():
        sid = str(sid)
        assert r.get("agent_ok") is True, f"源行 agent_ok != True: {sid}"
        assert isinstance(r.get("pass_rate"), (int, float)) and r["pass_rate"] >= 0, f"源行 pass_rate 非法: {sid}"
        e = dict(r)
        e.setdefault("evaluator_version", "legacy_harness")
        graded[sid] = e

    # 未决题 = manifest test \ 已评测; 必须全部可被 finalized 的 undetermined_ids 解释
    test_ids = {str(it["id"]) for it in json.load(open(os.path.join(SPLIT_DIR, "test", "items.json"), encoding="utf-8"))}
    missing = test_ids - set(graded)
    assert len(test_ids) == n_test, f"test items {len(test_ids)} != manifest {n_test}"
    assert missing == undetermined, f"缺集({len(missing)}) != undetermined({len(undetermined)}): {sorted(missing ^ undetermined)[:10]}"

    out = dict(graded)
    for sid in undetermined:
        out[sid] = {"id": sid, "agent_ok": False, "hard": 0, "soft": -3.0, "pass_rate": -3.0,
                    "fail_reason": "undetermined: HTTP500 infra, 裁决B不补跑",
                    "evaluator_version": "undetermined_placeholder"}

    # 最终校验
    assert len(out) == n_test, f"out {len(out)} != {n_test}"
    assert set(out) == test_ids, "out keys != test ids"
    n_graded = sum(1 for r in out.values() if r["agent_ok"] is True)
    n_undet = sum(1 for r in out.values() if r["agent_ok"] is False)
    base_hard = sum(int(r["hard"]) for r in out.values() if r["agent_ok"] is True)
    print(f"[check] n={len(out)} | graded(agent_ok True)={n_graded} | undetermined={n_undet} | "
          f"base_hard(graded)={base_hard} | base_rate={base_hard/n_graded:.4f}")
    if args.check:
        print("[check] OK (未写出)")
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[out] → {args.out}")


if __name__ == "__main__":
    main()
