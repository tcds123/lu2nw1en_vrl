#!/usr/bin/env python3
"""救回驱动 + 真实回归保护 (最小算法改进, 2026-12-14)。

## 与已有方案的区别
- `eval_on_routed` (纯 rescue): 只对 S₀-fail 题跑候选 → rescue 可观测, **regression 结构性=0 (盲)**.
- `eval_net` (A_net): 对**所有** S₀ 有效题跑候选 → rescue+regression 真观测, 但**成本=全量**.
- **本模块 (rescue-driven + regression guard)**: 救回驱动 (只对 S₀-fail 全量跑候选, 省钱) +
  回归保护 (对 S₀-pass 题**抽样**估 regression 率 + **上界护栏**), 用远小于 A_net 的成本给出
  net 的无偏点估计与保守上界, 防止 routed 式 "regression 盲" 把净收益虚高。

## 核心量
- rescue = #{S₀ fail → cand pass}   (全量, 因为只跑 fail 池)
- regression_hat = pass2fail_rate × N_pass   (抽样估计, 外推回 S₀-pass 全集)
- regression_upper = Wilson 上界 × N_pass   (保守上界, 用于护栏)
- net_point = rescue − regression_hat
- net_lower_guard = rescue − regression_upper   (护栏: 若 <= 阈值则判"回归风险高")

## 纯函数设计: 传入 sample/predict 回调, 便于 mock 零 API 验证。
"""
from __future__ import annotations
import math
import random


def _wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    """二项比例 Wilson 单侧上界 (k/n 的 95% 上界). n=0 → 1.0 (最保守)。"""
    if n <= 0:
        return 1.0
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = p + z2 / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)
    return min(1.0, (center + margin) / denom)


def eval_rescue_with_regression_guard(
    items, s0_cache, cand_fn, *,
    pass_sample_frac: float = 0.3, pass_sample_min: int = 20, pass_sample_max: int = 200,
    seed: int = 0, regress_guard_eps: float = 0.02,
):
    """救回驱动 + 回归保护评测。

    参数:
      items: [{id,...}], 会被过滤到 s0_cache 覆盖子集.
      s0_cache: {id: {pass_rate, ...}}; pass_rate>=1 → S₀-pass, ==0 → S₀-fail, <0/非数 → infra(排除).
      cand_fn: callable(item) -> {id, pass_rate, agent_ok}; 调候选 (mock 可注入).
      pass_sample_frac/min/max: S₀-pass 抽样规模控制 (frac 比例, 夹在 [min,max]).
      seed: 抽样确定性.
      regress_guard_eps: net_lower_guard 低于该值 → regress_risk=True.

    返回 dict:
      n_fail, n_pass_total, n_pass_sampled,
      rescue (int, 全量 fail 池救回数),
      regress_sampled (int, 抽样中 pass→fail),
      regression_hat (float, 外推点估计),
      regression_upper (float, Wilson 上界外推),
      net_point = rescue − regression_hat,
      net_lower_guard = rescue − regression_upper,
      regress_risk (bool),
      rescue_rate (rescue / n_fail), fail_cand_pass (int) ...
    """
    def _state(pr):
        if isinstance(pr, (int, float)) and pr >= 0:
            return 1 if pr >= 1.0 else 0
        return None

    its = [it for it in items if str(it["id"]) in s0_cache
           and _state(s0_cache[str(it["id"])].get("pass_rate")) is not None]
    fail_items = [it for it in its if _state(s0_cache[str(it["id"])]["pass_rate"]) == 0]
    pass_items = [it for it in its if _state(s0_cache[str(it["id"])]["pass_rate"]) == 1]

    # --- 救回: 全量 fail 池跑候选 ---
    rescue = 0
    fail_infra = 0
    for it in fail_items:
        r = cand_fn(it)
        if not r or not r.get("agent_ok", False) or not isinstance(r.get("pass_rate"), (int, float)) or r["pass_rate"] < 0:
            fail_infra += 1
            continue
        if r["pass_rate"] >= 1.0:
            rescue += 1

    # --- 回归保护: S₀-pass 抽样 ---
    n_pass = len(pass_items)
    k_samp = int(round(n_pass * pass_sample_frac))
    k_samp = max(pass_sample_min, min(pass_sample_max, k_samp)) if n_pass else 0
    k_samp = min(k_samp, n_pass)
    rng = random.Random(seed)
    sampled = rng.sample(pass_items, k_samp) if k_samp else []
    regress_sampled = 0
    pass_infra = 0
    for it in sampled:
        r = cand_fn(it)
        if not r or not r.get("agent_ok", False) or not isinstance(r.get("pass_rate"), (int, float)) or r["pass_rate"] < 0:
            pass_infra += 1
            continue
        if r["pass_rate"] < 1.0:
            regress_sampled += 1

    n_samp_valid = len(sampled) - pass_infra
    rate_hat = (regress_sampled / n_samp_valid) if n_samp_valid else 0.0
    rate_upper = _wilson_upper(regress_sampled, n_samp_valid) if n_samp_valid else 1.0
    regression_hat = rate_hat * n_pass
    regression_upper = rate_upper * n_pass
    net_point = rescue - regression_hat
    net_lower_guard = rescue - regression_upper

    return {
        "n_fail": len(fail_items), "n_pass_total": n_pass, "n_pass_sampled": len(sampled),
        "n_pass_samp_valid": n_samp_valid, "rescue": rescue, "fail_infra": fail_infra,
        "regress_sampled": regress_sampled, "pass_infra": pass_infra,
        "regress_rate_hat": round(rate_hat, 4), "regress_rate_upper": round(rate_upper, 4),
        "regression_hat": round(regression_hat, 3), "regression_upper": round(regression_upper, 3),
        "net_point": round(net_point, 3), "net_lower_guard": round(net_lower_guard, 3),
        "regress_risk": net_lower_guard < regress_guard_eps,
        "n_items": len(its),
    }
