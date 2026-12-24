# Stage 5 当前状态快照（2026-12-16，离线收口）

**研究方向不变**：验证 A1 能否通过更有效的知识积累与保留机制，改善最终 Skill 的真实解题表现，而不是单纯提高知识保留率。

## 状态一句话

**离线生产准备已冻结收口（NO-GO，未授权付费）；真实 A0/A1 实验未启动；等待三项独立授权。**

## 已完成（离线，0 API，0 Test）

| 阶段 | 产物 | 状态 |
|---|---|---|
| 范围修订 | `../stage5_appsplus_scope_revision_20261216.md` | 暂缓独立 Audit 建设；Train 积累 / 历史 Val 337 受限比较（标注历史使用、无独立 Audit、功效低）/ Test 严格隔离；交互实验暂停 |
| Stage 5.1 离线准备 | `../stage5_appsplus_preregistration_20261216.md`、`historical_audit`、`audit_inventory`、`power_revision`、`prelaunch_acceptance`、`interactions` | 历史血缘审计、A0（parent-fed）vs A1（证据锚定+局部补丁）协议 |
| 生产路径接线 + 离线验收 | `../stage5_appsplus_acceptance_report_20261216/` | fake transport 真实入口：A0/A1 父本接线、角色 wire、局部补丁、血缘、原子提交/崩溃恢复、预算限额、Test 白名单、父本哈希链、回执 |
| Stage 5.2 补充 | `../stage5_appsplus_stage52_20261216/` | 真评测器 99 历史样例三向 0 差异；chroot+nobody 隔离 14 项；冻结配置；预算重算；人工恢复 |
| 最终生产准备 | 本目录 | seccomp 网络隔离 + 无回退；评测器扩展 9 样例全匹配 + 337 题计时 77.4s；GLM 小批方案；完整预算表；风险清单；**NO-GO 裁决** |
| 冻结 | `FREEZE_MANIFEST_20261216.json` | 64 文件 SHA-256（21 代码 + 2 配置 + 22 证据 + 7 文档 + 11 最终交付 + 1 记忆）；manifest SHA 见 `FREEZE_MANIFEST.sha256`；`frozen_config.json` 源码/模板/数据 SHA 已刷新 |
| 授权清单 | `AUTHORIZATION_CHECKLIST.md`、`SMALLBATCH_22_EXECUTION_SCOPE.md` | 三项 P0 独立授权项 + 22 次小批执行细则 |

测试：7 套件全 OK（`unittest_all.log`）：os_isolation 7、prod 5、run 8、manual_recovery 8、manual_recovery_e2e 2、knowledge_mock 8、interaction_mock 3。

## 剩余阻塞（P0，均需单独授权）

1. **GLM 真实网关 live binding + 22 次小批协议验证**（未授权，0 API；范围/预算/判据见 `SMALLBATCH_22_EXECUTION_SCOPE.md`）。
2. **GLM-5.2 实际单价及完整预算核算**（仓库无单价；只到 token/attempt 上界与公式）。
3. **主机侧网络隔离策略确认**（进程内 seccomp 已阻断所有 socket；chroot 不隔离网络，需 ops 层防火墙/网关白名单签核）。

其余 P1/P2 风险见 `RISK_LIST_FINAL.md`（R1–R16）。

## 明确未做 / 禁止

- 未调用任何真实 API；未读取或修改 Test；未启动 A0/A1 正式实验；未补跑 Pro；未扩大训练池；未重设计 A0/A1。
- A0 为 **parent-fed**，不得冒称与历史原始 A0 完全一致（`frozen_config.json` 的 `fidelity_note`）。
- 下一次改动若需修改冻结文件，须走新版本 + 重签，不得静默覆盖冻结基线。

## 下一步授权事项

| 授权 | 内容 | 交付 |
|---|---|---|
| A | GLM live 路由绑定 + 22 次小批（≤32 attempts，输出上界 205,704 tokens） | 小批回执：回显/Thinking/finish/usage/A1 格式统计 |
| B | GLM-5.2 单价表 + 金额预算签核（含是否批准一次 solver 重试） | 签核后的完整金额预算与 `max_attempts`/`max_reserved_tokens` 硬上限 |
| C | 主机侧网络隔离策略确认 | 主机防火墙/网关白名单签核 |

A+B+C 获得并小批通过后，另行提交 Stage 5 主实验（A0/A1 两轮，历史 Val 受限比较）启动申请。**当前已停止，等待单独授权。**
