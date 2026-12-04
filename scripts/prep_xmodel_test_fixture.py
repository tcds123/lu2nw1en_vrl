#!/usr/bin/env python3
"""三方法 Test 评测流水线离线夹具 (0 API) — 验证 #123 守卫 + 配对统计可跑通。

指令 #4: 提前把正式评测流程准备好, 正式评测仍等 Skill 冻结; 不绕过 #123 守卫。

做什么 (完全不发 API):
  1. 加载正式 test S₀ cache (`pro_test_s0_cache.json`, 2765 行) + test split。
  2. 复刻 #123 守卫 (与 optimizer L1405-1409 逐字等价): len==2765 且逐 id 覆盖, 失败即 SystemExit。
  3. 把 optimizer 的 `run_one` monkey-patch 成确定性自旋桩 (hard = 由 S₀ hard 翻转的 fixed 函数),
     跑 `eval_independent` 一遍, 确认 eval 流水线 (线程池/infra 重试/闭合) 可端到端跑通。
  4. 在 2694 共同有效集上做 S₀ vs {cand} 的 McNemar 精确配对 (复用 optimizer `_mcnemar_exact_p`),
     打印 rescue / regress / 净增益 / p — 证明三方法配对骨架可用。

用法:
  python scripts/prep_xmodel_test_fixture.py
退出码 0 = 夹具全绿。
"""
import importlib.util
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
OPT = os.path.join(ROOT, "rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py")
CACHE = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_20261203/pro_test_s0_cache.json")
SPLIT_DIR = os.path.join(ROOT, "data/appsplus_seed42_boltonsplit")


def _load_optimizer():
    spec = importlib.util.spec_from_file_location("tf_opt_appsplus", OPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tf_opt_appsplus"] = mod  # dataclass/typing 解析需要注册
    spec.loader.exec_module(mod)
    return mod


def guard_123(test_items, s0_cache_test):
    """复刻 optimizer L1405-1409 (#123)。返回 missing 集合; 违例抛 SystemExit。"""
    if len(test_items) != 2765:
        raise SystemExit(f"[#48] ABORT: test_items={len(test_items)} != 2765 (Issue #123)")
    miss = {str(it["id"]) for it in test_items} - set(s0_cache_test)
    if miss:
        raise SystemExit(f"[#48] ABORT: test S₀ cache 缺 {len(miss)} 题 (Issue #123)")
    return miss


def main():
    mod = _load_optimizer()
    # 1. 正式 cache (dict by id) + test split
    s0_cache_test = json.load(open(CACHE, encoding="utf-8"))
    test_items = mod.load_split(SPLIT_DIR, "test")  # 与 optimizer 同 load (truncate_test_code)
    print(f"[load] test_items={len(test_items)} | s0_cache_test={len(s0_cache_test)}")

    # 2. #123 守卫
    miss = guard_123(test_items, s0_cache_test)
    print(f"[#123] PASS (missing={len(miss)})")

    # 3. eval_independent 端到端 (桩 run_one: hard = 1 iff S₀ hard==1, 即"完全不改"的零增益桩;
    #    有效集应为 2694, 与 S₀ 基线 hard 完全相等 → 净增益 0, 验证流水线闭合)。
    real_run_one = mod.run_one
    eff_hard = {sid: int(r["hard"]) for sid, r in s0_cache_test.items() if r["agent_ok"] is True}

    def stub_run_one(item, skill_content, stage="tf_b"):
        sid = str(item["id"])
        h = eff_hard.get(sid, 0)
        return {"id": sid, "difficulty": item.get("difficulty", "?"), "hard": h,
                "soft": float(h), "pass_rate": float(h), "agent_ok": True, "fail_reason": ""}

    mod.run_one = stub_run_one
    try:
        # 只在 2694 已评测题上跑 candidate (71 未决题无合法 S₀ 结果 → 不进有效分母)
        graded_items = [it for it in test_items if str(it["id"]) in eff_hard]
        ind = mod.eval_independent(graded_items, "STUB_SKILL", stage="fixture", infra_retries=0)
    finally:
        mod.run_one = real_run_one
    print(f"[eval_independent] N={ind['n_total']} valid={ind['n_valid']} "
          f"agent_fail={ind['n_agent_fail']} missing={ind['n_missing']} hard={ind['hard_count']}")
    assert ind["n_total"] == 2694, "评测集应 2694 (已评测题)"
    assert ind["n_agent_fail"] == 0, "桩不应产生 infra 失败"
    assert ind["n_valid"] == 2694, f"有效集应 2694 (实际 {ind['n_valid']})"

    # 4. 配对骨架: S₀ vs 桩 (净增益 0) —— 验证 McNemar 接线
    valid_ids = set(ind["valid_ids"])
    base_hard = sum(int(s0_cache_test[sid]["hard"]) for sid in valid_ids)
    paired = [(int(s0_cache_test[sid]["hard"]), int(ind["cand_by_id"][sid]["hard"])) for sid in valid_ids]
    rescue = sum(1 for b, c in paired if b == 0 and c == 1)
    regress = sum(1 for b, c in paired if b == 1 and c == 0)
    discord = rescue + regress
    p = mod._mcnemar_exact_p(discord, min(rescue, regress))
    print(f"[paired] valid={len(valid_ids)} S₀hard={base_hard} cand_hard={ind['hard_count']} "
          f"rescue={rescue} regress={regress} net={rescue-regress:+d} mcnemar_p={p:.3f}")
    assert rescue == 0 and regress == 0, "零增益桩不应有 discordant"
    assert base_hard == ind["hard_count"], "零增益桩 cand_hard 应 == S₀ hard"
    print("[fixture] ALL GREEN — #123 守卫 + eval_independent + McNemar 配对流水线可跑通 (0 API)")


if __name__ == "__main__":
    main()
