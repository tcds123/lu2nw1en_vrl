# Stage 5 v3 正式 Test 协议（2026-12-22 锁定，执行前冻结）

## 1. 冻结对象（不可改写）

| 对象 | 路径 | SHA-256 |
|---|---|---|
| S₀ | `outputs/stage5_formal_20261219/FINAL_FREEZE/S0.md` | = `stage5_appsplus_manifest_20261216.s0_source_file` = `40c8886c…` |
| A1 最终 Skill | `outputs/stage5_formal_20261219/FINAL_FREEZE/A1_final_ccbf651f.md` | skill `ccbf651f3ac6…`；file `e5f7b180715d1412…` |
| A0 最终 Skill | `outputs/stage5_formal_20261219/FINAL_FREEZE/A0_final_399d041c.md` | skill `399d041c7d33…`；file `70c4cf42f361d29a…` |
| SkillOpt 基线（真 SkillOpt 参考，GLM-5.2） | `outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md` | `ec52b41543ff64b7d9df57276923d795c8a368fedb8af61af6368c50bfd7d7d4…`（manifest `true_skillopt_reference_file`） |

算法版本：`stage5-formal-v3`（`scripts/stage5_formal_run_v3.py` + `stage5_prod_v2.py` + `stage5_patch_builder.py` + `stage5_os_sandbox.py`）。
原始 v3 记录：`outputs/stage5_formal_20261219/`（含 A1_r2_compose_recovery）；旧版 `outputs/stage5_formal_20261217/` 保留。
**Test 之前未访问；本协议冻结后只执行一次评测，不根据 Test 结果修改算法或重新选择 Skill。**

## 2. Test 数据

- `data/appsplus_seed42_boltonsplit/test/items.json`：2765 题（与 train 785/val 394 无 ID 重叠）。
- 本题集未被 `stage5_appsplus_prod.load_frozen_inputs` 读取（无 Test 白名单）；本协议显式以只读方式、一次性读取，仅用于评测，不进入任何训练/选择/消融调参。
- 评测使用与训练/门控完全相同的 `stage5_os_sandbox.evaluate_isolated`（chroot + nobody + seccomp 无网络），同一 evaluator 契约（hard=1 iff pass_rate==1.0；infra 按既有规则）。

## 3. 评测配置（统一）

对 4 个 Skill（S0、A0、A1、SkillOpt）逐题独立求解，配置完全一致：
- 模型 `glm-5.2`（与训练一致）；`temperature=0.0`；`enable_thinking=false`（GLM 训练口径）；`max_tokens=16384`；stream=true。
- system prompt = `SOLVER_SYSTEM_TEMPLATE.format(skill_section="## Skill\n<skill>\n\n")`（与训练/门控一致）；user = `SOLVER_USER_TEMPLATE.format(question)`（stdin/stdout）。
- 每题 1 次调用，无自动重试（若出现 infra，记录为 infra，不重试；与 gate 口径一致）。
- 评测顺序：S0、A0、A1、SkillOpt；各自独立 journal/cache；并发 1 请求（串行，与训练/门控一致；总调用 ≈ 2765×4 = 11,060）。
- 记录：逐题 hard、pass_rate、agent_ok、infra、fail_reason、usage（输入/输出 token）、latency。

## 4. 统计口径（冻结，不因结果修改）

- 主要比较：A1 vs A0、A1 vs S0、A0 vs S0、A1 vs SkillOpt、A0 vs SkillOpt 的逐题 hard 配对。
- 有效题集：各 Skill 的 agent_ok=True 且非 infra 的题；主分析用四个 Skill 共同有效集（并报告各自有效覆盖率；若任一覆盖 <95% 则按预注册报告缺失敏感性）。
- 报告：各臂准确率（hard 通过率）及 95% bootstrap CI（20,000 次按题重抽，种子 20261216）、逐题配对救回/回归表（b、c 计数）、双侧 exact McNemar 检验 p 值、S0-pass 保持率与真实回归数、S0-fail 救回数。
- 推理成本：每臂总输入/输出 tokens、平均每题 tokens、调用数、平均延迟；同时报告训练侧累计调用（v3：A1 1,706 / A0 2,080 / A1R2 恢复 338；旧版 3,989 保留不计入本比较）。
- 预注册验收次序（沿用 `stage5_appsplus_preregistration_20261216.md`）：① A1−A0 ≥ +3pp 且 95% CI 下界 >0 且 McNemar p<.05；② A1 相对 SkillOpt 若宣称超越须 CI 下界 >0 且 p<.05；③ 消融暂不做；④ S0-pass 真实回归 A1 不比 A0 恶化 3pp 以上。
- 不对 Test 结果做任何调参、重选、重置门控；Test 结果不回流到训练。

## 5. 输出

`outputs/stage5_formal_20261219/TEST_EVAL/`：`journal_<arm>.sqlite`、`result_<arm>.json`、`test_analysis.json`、`README.md`。
