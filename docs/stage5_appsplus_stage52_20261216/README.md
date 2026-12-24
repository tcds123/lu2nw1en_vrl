# Stage 5.2 APPS-Plus 启动前补充交付（2026-12-16，0 API，0 Test，离线）

本目录是 `stage5_appsplus_scope_revision_20261216.md` 之后、Stage 5.2 的四项补充交付。**付费 NO-GO 维持**；Test 未读取、未修改；未调用任何 API。所有数据来自冻结 manifest 的 Train/Val/S0 与历史已落盘产物。

## 1. 真实 APPS-Plus 标准 Evaluator 接入与逐题一致性（`evaluator_parity.json`）

- 接入：`scripts/stage5_os_sandbox.py::evaluate_isolated` 复用 `skillopt.envs.appsplus.evaluator` 的契约（extract_code / parse_test_pairs / stdout 归一化、hard/soft/pass_rate/fail_reason/error_type），**但实际执行改为 chroot jail + nobody**（见 §2）。`evaluate_historical_runtime` 复刻历史子进程 harness，仅用于离线对照，不进入生产门控。
- 固定历史样例来源（唯一、显式 allowlist）：`outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/_salvage_iter2/_s0_val_raw.json`（100 条 Boltonsplit Val 存储的 S0 响应，含历史 hard/soft/pass_rate/fail_reason/error_type/agent_ok）。其中 `3011` 不在 Bolton Val（已被协议剔除），跳过 → **99 条可比**。
- 逐题对照（99 条）：**A 真评测器 vs 历史存储**、**B Stage 5 隔离评测器 vs A**、**C 历史 harness 复现 vs A**：
  | 对照 | hard 不等 | pass_rate 不等 | agent_ok 不等 | infra 不等 |
  |---|---:|---:|---:|---:|
  | A vs 存储 | 0 | 0 | 0 | 0 |
  | B vs A | 0 | 0 | 0 | 0 |
  | C vs A | 0 | 0 | 0 | 0 |
- 样例覆盖：全过 58；0 分 31；部分通过（1/3、1/2、2/3）10；`fail_reason` 文本 99/99 一致。**这点是覆盖边界**：这 99 条没有 infra/EmptyCode/NoTests 样例（历史这些条在 `s0_cache_val_d5.json` 的 57 个 fn-call 中，本协议已排除），infra 分类仅由单元测试与 §2 的超时探针覆盖，见剩余风险 R1。
- 分类定义（已冻结）：`hard=1` 当且仅当 `pass_rate==1` 且非 infra；`infra=True` 当空代码、无测试、超时或 worker 执行失败且未通过任何用例；`agent_ok=False` 与 infra 同步。

## 2. Test 隔离升级到操作系统级（`isolation_test.json` / `isolation_test.log`）

- 实现：`stage5_os_sandbox.build_jail()` 在 `outputs/stage5_appsplus_jail_20261216/` 建最小 python3 chroot（仅 `usr/lib/etc/tmp/lib/lib64/dev`，**无 `/data`、无 `/proc`、无 `/bin/sh`、无 `/bin/cat`、无 host `/etc/passwd`**）；候选程序经 `chroot --userspec=65534:65534`（nobody）执行。`jail_available()` 每次评测前探针自检。
- 电池（14 项，见 log）：作为沙箱内 uid 65534：
  - 直接 `open()` Test 路径 → `FileNotFoundError`；`pathlib.exists()` → `False`；`../../..` 穿越 → `False`；
  - `os.system('cat …')` → 返回 32512（无 `/bin/sh`）；`subprocess(shell=True)` → `FileNotFoundError '/bin/sh'`；`execve('/bin/cat')` → 不存在；
  - 子 Python 进程（`/usr/bin/python3 -c "open(Test)"`）→ `FileNotFoundError`；`fork+execv('/usr/bin/python3')` → exit 1；
  - `listdir('/')` → `['dev','etc','lib','lib64','tmp','usr']`；`/proc/1/cmdline` 不存在；`/etc/passwd` 仅为 jail 内最小文件（uid 65534）。
- 网络探针：jail 内连 `127.0.0.1:1` 拒绝，DNS 失败；但 **chroot 不隔离网络**，外网 TCP 尝试在本机为超时（当前环境不可达）——这是环境属性不是沙箱保证。生产需主机防火墙/网关侧封堵，见剩余风险 R3。
- 对照（host 侧）：root 与 `setpriv` nobody 在 host 上均可读 Test（`setpriv_nobody_can_read=True`），说明**仅降权不够**，chroot 是必要层。
- 防御边界：评测执行已强制 fail closed（`SandboxUnavailable` 直接抛错，不会回退到非沙箱子进程）。

## 3. 冻结 A0/A1 提示模板、模型配置与 SHA-256（`frozen_config.json`）

- 模板 SHA-256（详见 JSON）：`a1_distill_system 9c8704dc…`、`a1_merge_system 3be99a5a…`、`a1_compose_system ff311a00…`、`solver_system_template 6511438e…`、`solver_user_template 257d6a4f…`；旧引擎 `REWRITER_SYSTEM 515bd8e4…`。
- wire：`model=glm-5.2`、`route=fixture://glm`、`response_models=['fixture-glm']`、`stream=True`、`enable_thinking=False`；按角色 cap/temp（rewrite 4096/0.7-0.9，solver/parent/gate 16384/0，distill 1500/0.3，merge 2000/0.3，compose 4096/0.3）；`hint_mode=generic`（`TF_MECH_HINT!=0` 直接拒绝）；`retry_policy=none`；attempt 与 reserved-token 上限来自 manifest。
- 源码 SHA-256（`stage5_run`, `stage5_appsplus_prod`, `stage5_os_sandbox`, `stage5_knowledge_mock`, 旧引擎, templates）与数据源 SHA（train/val/S0 manifest）一并记录。
- **A0 说明**：A0 是 **parent-fed** 版本（每轮继承 committed 父本、对当前父本整段重写），**不等同于历史原始 A0**；历史 A0 仅作描述性锚点（JSON 中 `arm_bindings.A0.fidelity_note` 明示）。
- 可审计性：`stage5_run.request()` 将 route/role/qid/round/slot/parent_sha256/prompt_skill_sha256/attempt/body 的 canonical JSON 作为 `calls.request` 落盘；响应含 model 回显、finish_reason、usage；`response_models` 校验缺失即 StopRun。

## 4. Token / 调用 / 金额 / 重试重算（`budget_recalc.json`）

计划：2 轮、每轮 70 Train、g=4、G=337 历史 Val（**历史使用，无独立 Audit**）、两臂 A0/A1、cap=16384。

| 项 | 每臂 2 轮 | 两臂合计 |
|---|---:|---:|
| rewrite（4×70×2） | 560 | 1,120 |
| train solver（4×70×2） | 560 | 1,120 |
| parent 诊断（70×2） | 140 | 280 |
| distill | 140 | 280 |
| merge + compose | 2 + 2 | 4 + 4 |
| gate（337×2，仅当候选≠父本，上界按每轮都门控） | 674 | 1,348 |
| **主计划合计** | **2,078** | **4,156** |
| 历史 Val bundle 消融（full + ablated，各 337） | — | 674 |
| **含消融合计** | — | **4,830** |

- **重试上界**：当前 runner 无自动重试；若未来批准“每个 solver 逻辑调用最多 1 次 infra 重试”，额外 solver 调用 3,422 → attempts 上界 **8,252**、额外输出 cap 上限 56.07M tokens。
- **真实历史 usage**（GLM S0 solver，已落盘）：Train 785 条 prompt 均值 1,250.8 / completion 均值 442.5（p95 930、max 16384）；Val 394 条 prompt 1,250.6 / completion 496.3（p95 1,087、max 16384）；finish=length 共 5 条。S0 实际总 token：Train 1,330,105，Val 688,809。
- **输入 token 估计**：本地无 GLM tokenizer，用 Qwen2TokenizerFast（`models/Qwen3-4B-Instruct-2507`）做代理量测（非 GLM 账单）：两臂输入约 **6.26M**（train 题面均 75 tokens 量级，详见 JSON）。
- **输出 token 上界**（按 cap）：两臂主计划 **61.10M**；把重试上界算上再加 56.07M。
- **金额**：仓库无 GLM-5.2 单价、按要求不编造。给出公式 `cost = in_tokens*price_in/1e6 + out_tokens*price_out/1e6` 与按输出 cap 上界的敏感性示例（如 out 价 1/2/5/10 元每百万 → 61.1/122.2/305.5/611.0，仅乘输出 cap 上界）。**需审批方提供实际单价/账单后才可核价**。
- 历史 evolver 各角色（rewrite/distill/merge/compose）**无逐调用 usage 落盘**，其 token 量只能按 cap 上界与代理量测估计，不能给真实账单数——这是预算精度风险 R4。

## 5. “请求已发出但无回执”人工恢复（`scripts/stage5_manual_recovery.py` + e2e 测试）

- 默认行为不变：`calls.status='reserved'` 时 `Journal.call` 抛 `StopRun('ambiguous request …')`，**不自动重放、不自动重复计费**。
- 人工决议表（append-only）：`list_ambiguous(db)` 列出待决；`record_decision(db, key, decision, operator, reason, evidence)` 三选一：`replay`（人工确认未计费 → 原行转 `voided`，runner 以 `key#r2` 重发一次）、`accept_infra`（确认已发出但无回执 → 写合成 infra 回执，按 infra 计入、不重发）、`abort`（停止）。需 operator + reason，evidence 记 SHA-256，已应用决策不可覆盖。
- 计费：`spent` 排除 `voided`；已发出未确认仍按 reserved 占额度。e2e 测试（`test_stage5_manual_recovery_e2e.py`）走真实 `stage5_run` 入口：无决议续跑 fail closed；`replay` 只重发一次并标记原行 voided，第三次续跑 0 调用；`accept_infra` 不重发、标记 manual_infra。
- 测试：`test_stage5_manual_recovery.py` 8/8、`test_stage5_manual_recovery_e2e.py` 2/2；既有 `test_stage5_run.py` 8/8、`test_stage5_appsplus_prod.py` 5/5、`knowledge 8/8`、`interaction 3/3` 全过。

## 6. 剩余风险（付费前必须关闭）

- **R1 Evaluator 对照未覆盖 infra 样例**：99 条历史样例无 infra/EmptyCode 类；infra 分类只经单测与超时探针验证。需补一组含 infra 的固定样例或接受该口径。
- **R2 真实网关未验证**：所有调用仍是 fixture transport；真实 GLM 的 model 回显、thinking 字段、finish_reason、usage 未在真实网关验证（需另行授权小批 wire 核对）。
- **R3 网络未在 OS 层隔离**：chroot 不隔离网络，jail 内仍可发起 socket；当前环境外连超时属于环境属性。生产须主机防火墙/网关侧阻断出网白名单，仅允许网关域名。
- **R4 角色 usage 缺失与 tokenizer 代理**：rewrite/distill/merge/compose 历史无 usage 落盘；输入 token 用 Qwen tokenizer 代理，与 GLM 可能有偏差；金额无单价，不能给可信总额。批准后需按角色实测 tokenizer 与真实单价重算。
- **R5 历史 Val 非独立、低功效**：337 题历史使用，+3pp 功效约 18.6%，结论只能是机制证据；不以随机切片冒充独立样本。
- **R6 evaluator 子进程开销**：隔离评测每用例起一次 chroot python（6s 超时），337×两臂×多轮可能显著慢于历史 in-process 评测；需实测量级后才可定 dry-run 墙钟。
- **R7 A1 模板格式遵循率未测**：三个 A1 系统模板已冻结哈希但未经真实模型验证 JSON/补丁解析成功率；付费前需离线/小批格式回放。
- **R8 崩溃后人工恢复是人工流程**：`after_transport` 或 `during_commit` 中断需人工 `record_decision`；若无人值守运行，会停在 fail-closed 状态并占用 reserved 额度。
- **R9 jail 依赖 host chroot 能力**：需 root+CAP_SYS_CHROOT 构建和 `chroot --userspec`；换环境（无该能力）时 `SandboxUnavailable` 会阻断评测（安全但不可运行）。
- **R10 A0 非历史原版**：parent-fed A0 与历史 A0 行为不同，任何 A0 数字不能与历史 A0 直接对比。

## 结论

离线补充验收：**PASS（离线，0 API，0 Test）**；付费启动申请条件：**仍为 NO-GO**。待批准方确认：R1–R10 中需单授权的项（真实网关 wire 核对、单价表、网络层隔离、A1 模板真实回放），以及 Stage 5 付费启动申请本身。
