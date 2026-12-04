#!/usr/bin/env python3
"""Pro (deepseek-v4-pro) S₀ 真实失败池 → Evolver cache 转换 (0 API)。

源: Pro Train S₀ 全量 785 响应 (run_train_20261202_172647/responses/*.json),
    schema 同 Evolver run_one 输出 (id/hard/soft/pass_rate/agent_ok/...).
出:
  1. train_s0_cache.json  — Evolver --s0_cache_train, 全 785 题 (幂等复用, 不重算)。
  2. pro_train_fail_pool.json — 合法失败池 = hard==0 且 agent_ok==True (剔除 infra),
     按难易排序。覆盖式轮换的池子 (164 → 由 covering rotation 跨 iter 覆盖)。
  3. 打印 infra (agent_ok==False) 与 hard==0 计数, 断言与 S₀ 报告一致 (fail 184).

范围: 仅 train785 (排除 BAD_IDS); 不含 val/test → 不污染评测。
"""
import argparse
import json
import os

TRAIN_RESP_DIR = ("/data/zhuldz/lunwen/outputs/rq3/p0_xmodel_deepseek_v4_pro/"
                  "run_train_20261202_172647/responses")
BAD_IDS = {"1333", "5199", "5743", "6090", "7413"}
OUT = "/data/zhuldz/lunwen/outputs/rq3/xmodel_evolver_pro_20261203"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp-dir", default=TRAIN_RESP_DIR)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--expect-fail", type=int, default=184)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cache = {}
    infra = []
    bad_leak = []
    for fn in os.listdir(args.resp_dir):
        if not fn.endswith(".json"):
            continue
        r = json.load(open(os.path.join(args.resp_dir, fn), encoding="utf-8"))
        qid = str(r["id"])
        if qid in BAD_IDS:
            bad_leak.append(qid)
            continue
        cache[qid] = r
        if r.get("agent_ok") is False:
            infra.append(qid)

    fail = [r for r in cache.values() if int(r.get("hard", 0)) == 0 and r.get("agent_ok") is not False]
    fail_ids = {str(r["id"]) for r in fail}

    # Evolver iter 2 起用 out_dir 下已存在的 train_s0_cache.json (precompute_s0 幂等读盘,
    # 存在 → 直接加载不重算)。去掉 infra 条目, 使 fail 池与 covering 池严格一致 (184, 不含 infra)。
    train_cache_out = {k: v for k, v in cache.items() if v.get("agent_ok") is not False}

    fail.sort(key=lambda r: (0 if r.get("difficulty") == "hard" else 1, float(r.get("pass_rate", 0.0))))

    cache_path = os.path.join(args.out_dir, "train_s0_cache.json")
    json.dump(train_cache_out, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pool_path = os.path.join(args.out_dir, "pro_train_fail_pool.json")
    json.dump([str(r["id"]) for r in fail], open(pool_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"[load] train785 responses: {len(cache)} | infra(agent_okFalse): {len(infra)} {sorted(infra)}")
    print(f"[load] BAD_IDS leak (应 0): {len(bad_leak)} {bad_leak}")
    print(f"[fail] 合法失败池 (hard0 & agent_ok): {len(fail)} (expect {args.expect_fail})")
    print(f"[out] cache: {cache_path}\n[out] pool: {pool_path}")
    if len(fail) != args.expect_fail:
        print(f"[WARN] 失败池 {len(fail)} != 期望 {args.expect_fail} — 排查")
    return {"n_cache": len(cache), "n_fail": len(fail), "infra": sorted(infra),
            "cache_path": cache_path, "pool_path": pool_path}


if __name__ == "__main__":
    main()
