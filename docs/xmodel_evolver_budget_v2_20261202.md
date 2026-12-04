# Pro/GLM Evolver 预算 v2 — 新训练规模 / 真实失败池 / 分层轮换 (2026-12-02, 0 API, 待批准)

> 对应执行决策 #4/#5: 弃 train_n=21, 保持 G=4 / iters=3, 覆盖式训练, 全合法失败参与; 据新规模重算预算。
> 本文 0 API, 不替换原算法, 不擅自扩大已授权额度; 仅**重算提案**, 待用户批准。

## 1. train_n 真实代码语义 (已核实, 关键)
`tf_skill_optimizer_appsplus.py:1158-1160`:
```python
fail_items_all = [it for it in train_all if int(s0_cache_train[id]['hard']) == 0]   # 仅 S₀ 失败题
fail_items_all.sort(key=lambda it: 0 if it.get("difficulty")=="hard" else 1)         # hard 题优先
train_items = fail_items_all[: args.train_n]                                         # ★ 截断
```
- `train_n` **不是**训练题总量, 而是**"每个 iter、从 S₀-失败池里取前 N 道做 rollout+蒸馏"的上限**。
- 原缺陷: `[:train_n]` **确定性截断** → 池大于 train_n 时尾部失败**永不参与**; 且**每个 iter 用同一批** (无轮换), 仅经验池累积 (max_pool=12)。
- 故"train_n 提到 80"在当前池 (Pro 21 / GLM 9) 下**无效果** (池<n, 全用) — 真正约束是**池大小**。

## 2. 设计 (分层轮换 / 覆盖)
- **train_n := min(80, F)** 其中 F = 该模型 S₀ 真实失败池 (Agent_ok==True ∧ hard==0, per S₀ 重跑后计)。
- **覆盖式轮换 (替换 `[:N]` 截断)**: 按 (hard题→easy题) 稳定分层, 每个 iter 滑窗取下一批; **F ≤ iters×G=12 时首 iter 全覆盖**, 否则 G=4 每 iter 且轮换直至覆盖。所有合法失败**至少参与 1 次**, 不静默截断。
- 经验池累积 max_pool 预注册 (见 D4); **不替换门控算法**, 只换训练选题调度。
- Val 失败**不**入池; Test 失败**不**入池。

## 3. 预期池大小 (以 V2 S₀ 重跑后为准, 0 API 估算)
- Pro: D2′ 审计可判真失败 ~3~6 (旧 arm1 池 21 含评测口径问题); V2 重跑后重计。
- GLM: 旧 legal_fail 9 (多为接口自包含失败); V2 重跑补齐 infra 后重计。
- **两者 F 预计 ≪ 80**, 所以 train_n=80 实际 = 全池, 轮换在 3 iter 内天然全覆盖。

## 4. 预算重算 (G=4, iters=3, val394×3 门控, 覆盖式, per call 2790 tok)
rollout = iters×min(F,G) + (iters−1)×max(0,F−min(F,G)) ···· 上限 F 全覆盖

| F | rollout | val 门控 | calls | tok | cap(×1.1) |
|---|--------|---------|-------|-----|-----------|
| 6 | 16 | 1182 | 1198 | 3.34M | 1317 |
| 9 | 22 | 1182 | 1204 | 3.36M | 1324 |
| 10 | 24 | 1182 | 1206 | 3.36M | 1326 |
| 21 | 46 | 1182 | 1228 | 3.43M | 1350 |
| 30 | 64 | 1182 | 1246 | 3.48M | 1370 |
| 40 | 84 | 1182 | 1266 | 3.53M | 1392 |

- **val 门控 (394×3=1182) 是主项**, 与 F 无关; rollout 随 F 缓增。
- **申请 cap = 1392/模型** (按 F=40 上界, 覆盖最坏情况留足; 实际按真实 F ≤ 此, 远低于上界)。原 v1 提案 1580 (基于 train_n=21 无覆盖的粗估 train rollout) **作废, 由本文替换**。
- 两模型 Evolver 小计 ≈ 2784 calls (live 计划 ~2400)。

## 5. 执行前置
- Phase A S₀ 跑完后确定 Pro/GLM 真实 F → 用本文公式重算实际 rollout, 实际 cap 仍 ≤1392/模型。
- 实现覆盖式轮换 (替换 `[:train_n]`) 为**预注册工程修复**, 不改门控/CI 阈值; D4 证据层另行预注册研究。
- 未获 Evolver 预算批准前**不启动** Evolver (S₀/SkillOpt 先跑)。
