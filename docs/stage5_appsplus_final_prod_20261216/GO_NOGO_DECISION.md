# Stage 5 正式启动前 GO/NO-GO 裁决（2026-12-16，离线，0 API，0 Test）

## 裁决

**NO-GO：不能启动 Stage 5 真实 A0/A1 实验。** 离线生产准备能力通过（网络隔离、评测器一致性、冻结配置、预算、人工恢复），但付费启动仍缺三项**只能由授权方提供**的条件：

1. **真实 GLM 网关小批协议验证尚未执行**（方案与费用已提交：`GLM_smallbatch_protocol.md`，22 调用，输出上界 205,704 tokens）。不能凭离线 fixture 推断真实网关回显/Thinking/finish/usage/格式遵循。
2. **GLM-5.2 实际单价表缺失**——金额无法核算；预算只到 token/attempt 上界与公式（`BUDGET_FINAL.md`）。
3. **live 路由绑定未建立**：`stage5_run.run` 目前只接受 `fixture://glm` + `paid_authorized=False`；需要授权后单独建立 live manifest/绑定（不得把 `fixture://` 改掉来“开跑”）。

## 已通过的离线项

| 项 | 结果 | 证据 |
|---|---|---|
| 网络隔离（chroot+nobody+seccomp） | PASS：AF_INET/INET6/UNIX/NETLINK/raw socket 全 EPERM；DNS 失败；host 服务 connect 拒绝；子进程（含 env 空）继承 filter；无 shim 时 `evaluate_isolated` 抛 `SandboxUnavailable`（不回退） | `network_isolation_acceptance.json/.log`，`test_stage5_os_isolation.py` 7/7 |
| 评测器一致性 | PASS：99 历史样例三向对照 0 差异；扩展 9 样例（空/非法块/崩溃/语法/超时/部分/无测试/正确/错误）hard、pass_rate、error_type 全匹配；337 题实测 77.4s（0.23s/题） | `../stage5_appsplus_stage52_20261216/evaluator_parity.json` |
| 冻结配置 | PASS：模板/模型/路由/角色参数/源码/数据 SHA 全冻结；A0 明示为 parent-fed（非历史原版） | `../stage5_appsplus_stage52_20261216/frozen_config.json` |
| 预算 | PASS（离线）：4,156 主调用；4,830 含消融；3,422 重试分配明示（train 1120 / parent 280 / gate 1348 / ablation 674）；输出 cap 上界 72.14M（含重试 128.21M）；输入代理 6.26M；无单价 | `BUDGET_FINAL.md` |
| 人工恢复 | PASS：reserved 默认 fail closed；`replay` 一次性 `#r2` 重发、`accept_infra` 不重发、`abort` 停止；append-only 审计；`spent` 排除 voided | `test_stage5_manual_recovery*.py` 10/10 |
| 全套件 | 7 个套件全 OK（见 `unittest_all.log`） | |

## 解锁条件（付费）
1. 授权方批复 `GLM_smallbatch_protocol.md` 并执行小批（≤23 调用，需 live 绑定），回执通过（回显=glm-5.2、thinking 空、usage 齐、A1 格式合法）。
2. 提供单价表，据 `BUDGET_FINAL.md` 核准金额与 `max_attempts`/`max_reserved_tokens` 硬上限。
3. 确认网络隔离的主机侧防火墙/网关白名单（seccomp 已挡进程内 socket，但不代替主机侧网络策略）。
4. 签核后单独提交 Stage 5 主实验启动申请（A0/A1 两轮，历史 Val 用途与低功效声明不变）。

**当前未启动任何真实实验；未读取/修改 Test。完成后停止，等待单独授权。**
