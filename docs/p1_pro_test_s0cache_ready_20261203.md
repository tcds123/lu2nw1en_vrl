# Pro Test S₀ cache 准备 + #123 守卫文档 (2026-12-03, 0 API)

指令 #4: 提前准备 #123 守卫所需的新版 S₀ Test cache 和三方法评测流程, 正式评测仍须满足 Skill 冻结
及测试协议要求, 不绕过守卫, 不让正常阶段切换再次成为人工审批点。

## 产物

| 文件 | 行数 | 语义 |
|------|------|------|
| `outputs/rq3/xmodel_evolver_pro_20261203/pro_test_s0_cache.json` | **2765** | 正式 Test `--s0_cache_test` (dict by id) |
| 守卫代码 `tf_skill_optimizer_appsplus.py` L1235+ | — | 加载后对 manifest test 缺行注入占位行 (仅当行数 < test 集合) |

行构成:
- **2694 已评测行** (`agent_ok=True`, 数值 `pass_rate>=0`): 原样保留 (仅补 `evaluator_version="legacy_harness"`), 不改 hard/soft/pass_rate。源: `outputs/rq3/deepseek-v4-pro/test_s0_cache.json` (2026-11-27 定稿)。
- **71 未决行** (`agent_ok=False`, `hard=0`, `soft=pass_rate=-3.0`, `evaluator_version="undetermined_placeholder"`): 源 `test_s0_finalized.json.undetermined_ids` (HTTP 500 基础设施异常, 用户裁决 B 不补跑)。**非 hard=0 真失败**, 下游按 `agent_ok==True 且 pass_rate 为数值>=0` 过滤时自然排除。

## 口径 + 守卫核对

- 基线 (2694 已评测): hard=2143, base_rate = 2143/2694 = **0.7955** (与 `test_s0_finalized.json.hard_rate=0.795471` 一致, 精确一致到 4 位)。
- `#123 守卫` (L1405-1409): `len(test_items)==2765` ✓; `{test ids} - set(s0_cache_test)` 为空 ✓ (2765 行覆盖全部 test id)。**守卫在冻结 Skill 后可直接通过, 不需人工另改 cache。**
- 占位注入 (L1235 块): 幂等且仅在行数 < test 集合时触发; 本 cache 已是 2765 行 → 注入 0 行 no-op。即使未来误传 2694 行 cache, 也会自动补 71 占位行, 行为确定。

## 冻结纪律

- 正式 Test **仅**用**冻结后**的 best skill (SkillOpt step 由 20 步预注册规则决定; Evolver 末轮 best), 本 cache 仅为评测所需的 S₀ 基线, 不含任何 candidate 结果。
- 不重跑冻结的 Val394 生成; 不覆盖 `outputs/rq3/deepseek-v4-pro/*` 历史产物 (源只读)。
- 生成脚本: `scripts/prep_xmodel_test_s0cache.py` (0 API, 含断言: out 行数==manifest test、缺集==undetermined、已评测行集合==源 keys)。

## 待办 (指令 #4 后半: 三方法评测流程)

- 夹具 (✅ 已完成, 0 API): `scripts/prep_xmodel_test_fixture.py` 离线自检 — #123 守卫 PASS; `eval_independent` 端到端跑通; McNemar 配对骨架跑通。全绿。
- **分母口径 (修正)**: 评测集必须在 **2694 已评测题**上跑 (71 未决题无合法 S₀ 结果 → 不进有效分母)。`eval_independent` 对全 2765 调 candidate 会让 71 未决题判为非 infra 的"失败"、污染分母; 故夹具/正式评测都只把 2694 已评测题交给 `eval_independent`。S₀ 基线同为这 2694 题 hard=2143 (rate 0.7955)。三方法配对均在此 2694 共同有效集。
- SkillOpt 路径: SkillOpt 的 test 评测需确认其 test S₀ 对照同口径 (2694)。正式配对前核对。
- 配对比较 + 冻结: 等 Pro SkillOpt 20/20 + Pro Evolver 3 iter 完成后再执行正式评测 (Skill 冻结前置条件未满足前不跑)。
