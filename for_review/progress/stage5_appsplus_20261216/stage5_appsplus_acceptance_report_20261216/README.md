# Stage 5 APPS-Plus 生产路径接线与离线验收报告（2026-12-16）

**结论：离线验收 PASS（fake transport，0 API，0 Test）；付费 NO-GO 维持。**
本报告是 `stage5_appsplus_scope_revision_20261216.md` 第 1 项（A0/A1 生产路径接线 + 离线验收）的交付证据。所有证据文件由 `python scripts/stage5_accept.py` 生成，位于 `logs/` 与 `evidence/`。

> **真实性边界**：全部为离线假传输演练。A1 实际接入了 `stage5_run` 真实入口、真实冻结输入（Train / Boltonsplit Val / S0，SHA 固定）与文件+网络守卫；模型调用由 fixture transport 代替，evaluator 为标签桩，**不是真实模型行为或性能证据**。

## 1. 逐项验收

| # | 项目 | 结果 | 证据 |
|---|---|---|---|
| 1 | 入口与授权边界 | PASS：`paid_authorized` 必须是 False；`mode` 必须是 `offline-fixture`；route 必须是 `fixture://glm`；`model` 必须是 `glm-5.2`。任何付费/在线调用被 `run_offline_guarded` 与 `stage5_run.run` 双重拒绝。 | `logs/test_stage5_run.py.log` `test_paid_or_non_allowlisted_input_rejected` |
| 2 | 冻结输入身份 | PASS：Train 785 行（SHA `2fd2b354…2019`）、Boltonsplit Val 394 行（SHA `55667532…d54c`）、S0（SHA `40c8886c…4d2`）按 manifest 校验。 | `stage5_appsplus_prod.load_frozen_inputs`（脚本首段） |
| 3 | 数据角色隔离 | PASS：Gate 只取历史 Val 337 个可计分 qid（207 S0-pass + 130 S0-fail）；57 个 fn-call infra 排除；Train 与 Gate ID 无交集；两轮训练题各 2 个不同 qid。 | `evidence/summary.json`、`test_stage5_run.py` `test_real_inputs_guard_and_no_test_access` |
| 4 | A0/A1 父本接线 | PASS：两臂共用 `stage5_run` 父本解析；A0 走旧 distill/merge/compose（v2=False），A1 走证据锚定 + 局部补丁；第二轮 rewrite/merge/compose 的入参 `parent_sha256` 等于第一轮 committed。 | `evidence/parent_chain_round2_wire.json` `equal=true`（10 条 wire） |
| 5 | 角色 wire 参数 | PASS：所有调用 `stream=True`、`enable_thinking=False`、`body_model=glm-5.2`、`attempt=1`，cap 与温度按 `ROLE` 表（rewrite 0.7/0.8/0.9/0.7 4096，solver/gate 0.0 16384，distill 0.3 1500，merge 0.3 2000，compose 0.3 4096）。 | `evidence/wire_ledger_A1_fixture.json`（718 条调用，7 个角色） |
| 6 | 字节保真与局部修补 | PASS：`accepted_patch` 要求 parent_sha256 一致、before_hashes 一致、保护段不可动、≤2 条触达；非法/陈旧补丁记 `patch_error` 且不改变父本。 | `test_stage5_run.py` `test_rejected_or_stale_patch_does_not_change_parent` |
| 7 | 知识血缘（三类 ID） | PASS：确保 `exp_id`（occurrence）→ `knowledge_id` → `clause_id` 映射；去重必须指向 retained 代表，且合并后血缘保留；missing/冲突/unknown 显式记。 | `test_stage5_run.py` `test_a0_and_a1_inherit_and_role_wire`（A1 断言 lineage 包含代表 ID） |
| 8 | 提交原子性与崩溃恢复 | PASS（见 §3 注入矩阵）：`during_commit` 崩溃后无半写 round，恢复后只重放未落盘调用，spent 不重置。 | `evidence/crash_*.json` |
| 9 | 预算与限额 | PASS：`max_attempts` / `max_reserved_tokens` 在 reserve 前检查；达到上限 fail closed；manifest 变更拒绝续跑。 | `test_stage5_run.py` `test_attempt_budget_not_reset`，`evidence/summary.json` |
| 10 | Test 访问隔离 | PASS（见 §4）：`test/`、`tests/`、`test_*` 路径在 `access_guard` 文件打开层被拒绝；入口全程无 Test 路径尝试；socket 被禁用。 | `evidence/test_guard_A1.json`、`evidence/test_access_blocked.json` |
| 11 | 历史 Val 受限比较 | PASS（离线）：`compare_frozen_val` 仅在两轮 committed 后运行，状态标 `historical_val_descriptive`，不写 rounds 表；337 题共同分母。 | `evidence/bundle_historical_val_fixture.json`（fixture 下 uniq_rescue=130 是标签桩产物，**不是真实性能**） |

## 2. 实际测试日志摘要

4 个套件全部 exit=0（原文在 `logs/`）：

| 套件 | 用例 | 结果 |
|---|---:|---|
| `test_stage5_run.py` | 8 | OK |
| `test_stage5_knowledge_mock.py` | 8 | OK |
| `test_stage5_interaction_mock.py` | 3 | OK |
| `test_stage5_appsplus_prod.py` | 5 | OK |

产物：`evidence/summary.json`；逐条日志 `logs/<suite>.log`，例如：

```
test_real_inputs_guard_and_no_test_access ... ok
test_test_path_blocked_at_open_layer ... ok
Ran 5 tests in 0.304s
OK
```

## 3. 失败注入结果（`scripts/stage5_accept.py`，真实入口 + fixture transport）

| 注入点 | 首次结果 | 检查点 | 恢复结果 |
|---|---|---|---|
| `before_reserve`（发出前） | 崩溃，0 调用 | 0 行 calls | 续跑完成，718 调用，spent=718 |
| `after_transport`（发出后未收 receipt） | 崩溃，1 调用（status=reserved） | 1 行 reserved | 续跑 **StopRun: ambiguous request**，0 新调用，不自动重放 |
| `during_commit`（round 提交事务中） | 崩溃，359 调用全 receipt | 0 行 rounds，359 receipt | 续跑完成，仅补后半轮，总计 718，spent 不重置 |

对应文件：`evidence/crash_before_reserve.json`、`crash_after_transport.json`、`crash_during_commit.json`。
另见 `test_stage5_run.py::test_process_death_during_commit`（`os._exit(73)` 绕过 Python 回滚，SQLite 事务恢复）与 `test_hard_crash_window_fails_closed`。

## 4. Test 访问拦截证据

1. **打开层**：`evidence/test_access_blocked.json`
   - 尝试 `data/appsplus_seed42_boltonsplit/test/items.json` → `TestAccessBlocked: test path blocked: …`。
2. **入口全程**：`evidence/test_guard_A1.json`
   - 主演练 `R.run` 阶段记录 5 次文件打开尝试（intake ×3 + legacy source ×2；sqlite 经由已放行路径打开），`blocked=[]`，`test_like_attempts=[]`，网络尝试 0（socket guarded）。
3. **显式校验**：`scripts/stage5_appsplus_prod.py::load_frozen_inputs` 拒绝任何含 `test` 路径的源；`parent_inputs` 拒绝 Test-like qid；`write_receipts` 拒绝写入任何 test 路径。
4. **wire 层**：718 条调用 key 中无 `test` 字样（`stage5_accept.py` assert）。

## 5. 父本哈希链（fixture 演练，`evidence/parent_chain_A1.json`）

```
S0       parent=-                                  committed=607686d272ae0d234cac4fc35307a202c9c43be2a20e9fcdc941040c78da57e7
round 1  parent=6076…7e7  candidate=6fcee93a…555  committed=6076…7e7  accepted=false
round 2  parent=6076…7e7  candidate=ef891845…2db  committed=ef891845…2db accepted=true
```

- 两轮 `parent_sha256` 链条闭合：round2.parent == round1.committed == S0（round1 拒绝候选所以不变）。
- round2 的 10 条 rewrite/merge/compose 请求 `parent_sha256` 均为 round1 committed（`equal=true`），证明第二轮合成读取的是实际 committed 父本而非 proposed。
- 回执：`evidence/receipts/receipt_A1_accept-A1.json`（含 manifest_sha256、chain、spent）。

**注意**：该链是 fake transport 产物，用于证明接线与哈希校验正确；不是真实 GLM 运行的哈希。

## 6. 代码改动（最小）

- 新增 `scripts/stage5_appsplus_prod.py`：冻结 manifest 读取与 SHA 校验、历史 Val 337 可计分集构造（含 S0 硬标签）、训练 S0-fail 池构造、`access_guard` 文件/网络守卫、`run_offline_guarded` 单一入口、父本链与回执写出、A1 生产提示模板。
- 修改 `scripts/stage5_run.py`：round 提交时写 `round_stamps`；续跑校验已 committed 快照哈希；强制 `hint_mode=generic` 且拒绝 `TF_MECH_HINT=1`；允许 manifest 提供 A1 system 模板（缺省保持原 fixture 文本）。
- 新增 `scripts/test_stage5_appsplus_prod.py`（5 测试）与 `scripts/stage5_accept.py`（证据生成）。
- 未改动：旧 `tf_skill_optimizer_appsplus.py` launcher、S0 缓存、Test split、旧结论。

## 7. 剩余风险（付费前必须关闭）

1. **无真实模型调用**：fixture transport 只证明调用契约/角色/参数/落盘，不证明 GLM 网关实际回显、thinking 字段、finish 与 usage。需真实网关单题/小批 wire 原件核对（单独授权）。
2. **无真实 evaluator 接入**：`evaluator` 是标签桩；生产需接 APPS-Plus stdin 执行器（`skillopt.envs.appsplus.evaluator`）并处理 337 题中 fn-call 排除口径与 infra。
3. **无真实预算数字**：`max_reserved_tokens` 为保守上界，真实 tokenizer 量测和单价未定；演练中 token 上界设 60M 才跑完 2 轮小样本。
4. **Test 拦截只在 Python 打开层**：子进程 / C 扩展 / shell 可绕过；生产需 OS 级（只读挂载/命名空间/文件权限）与网关侧隔离。
5. **真实 APPS-Plus Train 785 全量未跑**：验收只用 4 题训练子集 + 337 历史 Val；A0/A1 真实结果、知识保留率、独特救回均未测。
6. **历史 Val 非独立**：337 题已参与原 GLM 门控与 SkillOpt 选择，且功效仅 ~18.6%（+3pp）；只能作机制证据，不能作正式泛化结论。
7. **A1 生产提示模板是草案**：`A1_DISTILL/MERGE/COMPOSE_SYSTEM` 尚未冻结哈希，也未经真实模型验证格式遵循率；需在批准前冻结并做离线格式回放。
8. **崩溃窗口保守策略**：`after_transport` 中断会把该题充值为 `reserved` 且拒绝重放（fail closed），可能需人工决断；未实现自动处理策略。
9. **A0 与原历史实现非逐字一致**：A0 共用父本接线（parent-fed），与原 launcher 不同，历史 A0 只能作描述性锚点。
