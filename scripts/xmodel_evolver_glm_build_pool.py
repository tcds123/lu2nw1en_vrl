#!/usr/bin/env python3
"""GLM (glm-5.2) S₀ 真实失败池 → Evolver cache 转换 (0 API)。

与 pro_build_pool 对称, 但源为 **thinking-off 新基线** train785 cache (dict id->row),
并套用 net_gate 严格失败池契约 (用户裁决 #179/#180/#181):
  合法失败 = agent_ok==True AND pass_rate>=0 AND hard==0 (剔除 infra/哨兵/截断空行)。

源: <out_dir>/train_s0_cache.json (glm_s0_run_launch.py --which train 产物)。
出:
  1. <out_dir>/train_s0_cache.json  已就地 (幂等; 本脚本回写仅去 infra, 不动合法行) — 供 --s0_cache_train。
  2. <out_dir>/glm_train_fail_pool.json — 失败 id 列表, 按 (易→难) 排序, covering rotation 跨 iter 覆盖。

范围: 仅 train785 (排除 BAD_IDS); 不含 val/test → 不污染评测。
"""
import argparse
import json
import os

BAD_IDS = {"1333", "5199", "5743", "6090", "7413"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True,
                    help="含 train_s0_cache.json 的 GLM S₀ out_dir")
    ap.add_argument("--expect-fail", type=int, default=-1,
                    help="期望失败池大小 (核对; -1=不核对, 因 GLM 新基线大小未知)")
    args = ap.parse_args()

    cache_path = os.path.join(args.out_dir, "train_s0_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8"))
    if not isinstance(cache, dict):
        raise SystemExit(f"cache 应为 dict id->row, 实际 {type(cache)}")

    infra, sentinel, bad_leak = [], [], []
    clean = {}
    for qid, r in cache.items():
        qid = str(qid)
        if qid in BAD_IDS:
            bad_leak.append(qid)
            continue
        clean[qid] = r
        if r.get("agent_ok") is False:
            infra.append(qid)
        elif not isinstance(r.get("pass_rate"), (int, float)) or r.get("pass_rate", -1) < 0:
            sentinel.append(qid)

    # 严格 net_gate 失败池: agent_ok==True & pass_rate>=0 & hard==0
    fail = [r for r in clean.values()
            if r.get("agent_ok") is True
            and isinstance(r.get("pass_rate"), (int, float)) and r.get("pass_rate") >= 0
            and int(r.get("hard", 0)) == 0]
    fail.sort(key=lambda r: (0 if r.get("difficulty") == "hard" else 1,
                             float(r.get("pass_rate", 0.0))))

    # 回写 clean cache (去 infra/哨兵/bad), Evolver 读盘不重算。
    json.dump(clean, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pool_path = os.path.join(args.out_dir, "glm_train_fail_pool.json")
    json.dump([str(r["id"]) for r in fail], open(pool_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"[load] train785 cache rows: {len(cache)} | clean: {len(clean)}")
    print(f"[load] infra(agent_okFalse): {len(infra)} {sorted(infra)}")
    print(f"[load] sentinel(pass<0): {len(sentinel)} {sorted(sentinel)}")
    print(f"[load] BAD_IDS leak (应 0): {len(bad_leak)} {bad_leak}")
    print(f"[fail] 合法失败池 (agent_ok & pass>=0 & hard0): {len(fail)}"
          + (f" (expect {args.expect_fail})" if args.expect_fail >= 0 else ""))
    print(f"[out] cache: {cache_path}\n[out] pool: {pool_path}")
    if args.expect_fail >= 0 and len(fail) != args.expect_fail:
        print(f"[WARN] 失败池 {len(fail)} != 期望 {args.expect_fail} — 排查")
    return {"n_cache": len(cache), "n_clean": len(clean), "n_fail": len(fail),
            "infra": sorted(infra), "sentinel": sorted(sentinel),
            "cache_path": cache_path, "pool_path": pool_path}


if __name__ == "__main__":
    main()
