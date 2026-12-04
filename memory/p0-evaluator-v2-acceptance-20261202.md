# P0 · Evaluator v2 验收 + 现有产物重判 + 阶段 1 预算 (2026-12-02, 0 API)

## 结论速览
1. **v2 落地**: `rl/train/verl1/skill_evolution/appsplus_eval_v2.py`; **16/16 回归测试**通过 (`tests/test_appsplus_eval_v2.py`, 含生产 `run_one` 端到端)。
   冻结协议未改 (`tf_skill_optimizer_appsplus.py` / `appsplus_contract_oracle.py` 无修改; v1 `RULES_HASH=e7a96b2aa6751b0c` 保留)。
2. **Issue #153 更正 (#153a)**: 当前 split 上 **v1↔v2 路由完全等价, 0 误路由** (val 338/45/12, train 71/8/1, test 2474/260/31)。
   审计中 "52/57 stdin 误送 fncall" 对当前数据**不成立** (数据版本差异); v2 真实收益 = fncall harness 缺陷 B/A/C/D + stdin 继承超时 + 比较口径。
3. **重判**:
   - Flash val100 缓存 v2 重判 **65→65, 0 flips** (与 v1 同); 兼容口径 60 (丢 131/4299/4870/737/964 — B 类 print 污染假失败, v2 恢复);
   - Pro test 551 fail / Pro val 28 / Pro train 17 缓存**无 response 文本 → 不可重判**;
   - **Flash "+2.68 pp" 逐题 response 未持久化 → 永久不可恢复** (仅剩 test 聚合量)。
4. **Val 394/99/295 复核一致**; 99 缓存**复用资格保留** (同 split/同题/v2 复判记录/不跨 model/truncate 口径一致)。
5. **阶段 1 预算**: **295** 次 Flash S₀ (+ 可选 D2′-C 复核 18) = **≤313**。停止规则 S1/S2 不变。

## 三类划分
- 确认假失败: 参解 7379/5395/3606/1843/4270/3225/5329 (v2 恢复); 兼容口径 5 道。
- 真实失败: ≥6 {5987 7205 3324 5449 6911 3516} + 7379/5395 需重算 (实为假失败), 1430 = bad_ref; 6775 fncall 自身坏。
- 不可恢复: Flash +2.68pp; Pro/GLM 缓存 (无 response); arm1 17 道 entry-guard (缺 response)。
- **不可判 ≠ 假失败**: 无 response 的缓存一律列不可恢复, 不并入任何池。

## Manifest (v2 冻结)
- evaluator_v2 `706f08b7…2844`; oracle `a5d40b7f…43c2`; skillopt evaluator `b01ddbf6…b6b5`。

## 产物
- `docs/p0_evaluator_v2_acceptance_20261202.md` (§A–§H)
- `outputs/rq3/p0_eval_v2/{flash_val100,summary}.json`, `outputs/rq3/p0_eval_v2/legacy/flash_val100.json`
- Issues: #153a (范围更正), #155 (子进程继承 stdin 超时)

## 下一步
- 阶段 1 启动需用户批准 (295 Flash); 启动前校验 manifest sha 不变。
- Pro/GLM 失败池需新采样才可 v2 定性 (阶段 2+)。
- Test 集最终确认前 v2 重跑 (不用于选题)。
