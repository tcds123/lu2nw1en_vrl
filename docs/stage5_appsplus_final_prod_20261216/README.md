# Stage 5 最终生产准备交付（2026-12-16，离线，0 API，0 Test）

| 交付 | 文件 |
|---|---|
| GO/NO-GO 裁决 | `GO_NOGO_DECISION.md` — **NO-GO**（离线能力通过，缺真实网关小批授权、单价、live 绑定） |
| 最终风险清单 | `RISK_LIST_FINAL.md`（R1–R16，P0 三项阻塞） |
| 网络隔离验收日志 | `network_isolation_acceptance.json` / `.log`（chroot+nobody+seccomp；AF_INET/INET6/UNIX/NETLINK/raw 全拒；子进程继承；无回退） |
| Evaluator 扩展一致性报告 | `../stage5_appsplus_stage52_20261216/evaluator_parity.json`（99 历史样例 0 差异 + 9 扩展样例全匹配 + 337 题计时 77.4s） |
| GLM 小批协议验证方案 | `GLM_smallbatch_protocol.md`（22 调用 / attempts 上限 32 / 输出上界 205,704 tokens / 出站字段 / 回显/Thinking/finish/usage / A1 格式指标） |
| 完整预算表 | `BUDGET_FINAL.md`（4,156 主计划 / 4,830 含消融 / 3,422 重试分配 / 72.14M 输出 cap / 输入代理 6.26M / 金额敏感性） |
| 全套件日志 | `unittest_all.log`（7 套件全 OK） |

新增/修改脚本：`scripts/stage5_nonet.c`（seccomp LD_PRELOAD shim）、`scripts/stage5_os_sandbox.py`（seccomp 集成 + `evaluate_isolated` 对齐真实 evaluator 分类）、`scripts/stage5_52_evaluator_parity.py`（扩展样例+计时）、`scripts/stage5_52_isolation_test.py`（seccomp 探针）、`scripts/test_stage5_os_isolation.py`（7 测试）。

测试计数：`test_stage5_os_isolation` 7、`test_stage5_appsplus_prod` 5、`test_stage5_run` 8、`test_stage5_manual_recovery` 8、`test_stage5_manual_recovery_e2e` 2、`knowledge_mock` 8、`interaction_mock` 3 —— 全 OK。

未做：任何真实 API 调用、Test 读取/修改、A0/A1 正式运行、A0/A1 重设计、数据集扩张。

## 收口冻结与授权（2026-12-16 追加）

| 交付 | 文件 |
|---|---|
| 冻结清单（64 文件 SHA-256） | `FREEZE_MANIFEST_20261216.json`（SHA 见 `FREEZE_MANIFEST.sha256`） |
| 三项 P0 独立授权清单 | `AUTHORIZATION_CHECKLIST.md` |
| 22 次小批执行范围/预算/判据/停止条件 | `SMALLBATCH_22_EXECUTION_SCOPE.md` |
| 当前状态 / 已完成 / 剩余阻塞 / 下一步授权 | `STAGE5_STATUS_20261216.md` |
