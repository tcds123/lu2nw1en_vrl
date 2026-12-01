# GLM-5.2 (#27/#19) train S₀ 基建失败补跑 — 2026-11-30 状态快照

**状态**: 进行中 (engine4, 串行逐题, 每题外框 600 s, 单次 socket 超时 240 s)
引擎: `data/offline/rq3_engine/refill_one.sh` (v2) + `scripts/rq3_a_refill.sh`; 1 API 请求/次, RPM 12, workers 2 冻结不变。
日志: `outputs/rq3/glm-5.2/refill_engine4.log`, `refill_engine.tsv`, 单题 `refill_engine_<id>.log`。

## 当前口径 (80 题, train[:80] seed42 capped split)

| 类别 | n | 说明 |
|---|---|---|
| 有效通过 | 43 | 全部 `interview` 难度 |
| 有效失败 (legal) | 9 | 1430 3516 5089 5395 5449 5987 6911 6968 7205 |
| 基础设施失败 | 28 | 194 262 362 560 864 1052 2295 … 7379 (见 cache) |
| 合计 | **80** | ✅ 43+9+28=80 |

**⚠️ 更正 (2026-11-30, 见 p1-5 §3.4)**: 上句 "7 道 stdin" 是错的 —— 用 `^def` 正则判风格时 `class Solution:`
题面被误判为 stdin。实测 9 道 legal 失败的构成:
- **7 道 `class Solution` NameError**: 1430 3516 5395 5449 5987 6911 7205 (fail_reason 为
  `_d5_pair_0.py line 22: sol = Solution() ... NameError`), 均被 `_evaluate_fn_call` 路由
- **2 道 stdin 输出格式**: 5089 (精度 47052.10714286 vs …857), 6968 (tab vs space)

⟹ 训练池 legal 失败 **以接口自包含失败为主体**, 与 Pro 池同构 (Pro 4 道 class-Solution + 其余格式)。
"D2 按风格分层在本 split 不可直接实施" 的结论 **需重新评估**: 训练题里 fn-call 路由有 9 道,
其中 7 道真实失败 → def/class 类失败 **确实在训练池里** (只是被旧口径漏数)。
→ 原三路径 (a)/(b)/(c) **撤回**, 待重新裁决。

## 可选留 (不可更改) 参数

config 均为 frozen: model glm-5.2, base https://aimpapi.midea.com/t-aigc/aimp-glm/v1, max_tokens 16384,
temp 0, stream false, thinking server_default, g=4, iters=3, num_exp=3, max_pool=12, train_n=21, val 100, test 2675。

## 补跑前的关键事实 (用户要求的 80 题口径核对)

- 有效通过 43 + 有效失败 9 + 基础设施失败 28 = **80** ✅
- API attempts: 上一个 summary `attempts_http=208` (含重试), tracker=`calls=52, completion_tokens=162471`
  → 单题上限超长生成 (162471 ≈ 16384 × 10, 说明多次重试/多次生成被计费)
- 缓存覆盖: `train_s0_cache.json` 80/80 条, 每条 `agent_ok` 已标 False 的 28 道 infra 全在。

## 中期结果 (2026-11-30 02:29 UTC, engine4)

| id | 结果 | wall |
|---|---|---|
| 194 | STILL_INFRA | 600 s (×2) |
| 262 | **RECOVERED** (hard=1) | 291 s |
| 362 | STILL_INFRA | 600 s |
| 560 | STILL_INFRA | 600 s |

单题 600 s 仍未回的题 → 网关长尾 (>600 s) 是主因; 262 在 291 s 内正常返回, 说明网关基本可行,
问题在于长尾概率高 (~3/4 长尾)。串行 28 题的最坏情况 ≈ 28 × 600 s ≈ 4.7 h。

## 待办

- [ ] engine4 完成 28 道 → 记录最终 43/9/28 是否变化
- [ ] 裁决 legal fail pool 路径 (a)/(b)/(c)
- [ ] 加 Evolver fail pool `agent_ok is True` 硬断言后, 再启动 #19 GLM Evolver
