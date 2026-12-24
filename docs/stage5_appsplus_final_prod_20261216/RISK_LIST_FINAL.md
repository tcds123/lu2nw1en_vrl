# Stage 5 最终生产环境风险清单（2026-12-16）

按付费启动前是否必须关闭排序。P0=阻塞付费；P1=需带条件授权；P2=已知残余风险。

| # | 级别 | 风险 | 现状证据 | 关闭条件 |
|---|---|---|---|---|
| R1 | **P0** | 真实 GLM 网关未验证（模型回显、enable_thinking=false 生效、finish_reason、usage、A1 JSON/Patch 遵循率） | 全为 fixture transport；小批方案已写（22 调用，输出上界 205,704 tokens） | 授权并执行 `GLM_smallbatch_protocol.md`，回执通过 |
| R2 | **P0** | 无 GLM-5.2 单价；金额无法核算；角色 usage 缺失（rewrite/distill/merge/compose 无历史 usage） | `BUDGET_FINAL.md` 只给上界与公式；S0 有真实 usage（均值 prompt 1250/completion 442） | 提供单价表；成本按账单核；小批后按角色实测 usage 校准 |
| R3 | **P0** | `stage5_run` 只接受 `fixture://glm` + `paid_authorized=False`；无 live 绑定 | 代码级拒绝（offline fixture only） | 单独授权建立 live manifest/绑定，不改离线 fixture |
| R4 | **P1** | 主机侧网络策略未确认：seccomp 在进程内禁 socket，但 chroot 本身不隔离网络，主机若无外网封堵，jail 以外的进程或非 Python 二进制（当前 jail 仅 python3）仍可出网 | `test_stage5_os_isolation.py` 验了 jail 内被 seccomp 拒绝；主机侧未测 | 主机防火墙/网关白名单签核；jail 内只留 python3 |
| R5 | **P1** | 337 历史 Val 非独立（已参与历史门控与 SkillOpt 选择）且功效低（+3pp 约 18.6%） | 预注册/修订记录；结论只能作机制证据 | 不宣称正式泛化；如需正式结论再谈独立样本 |
| R6 | **P1** | infra 样例在历史 99 条中为 0；扩展 9 样例已一致，但真实分布中的 infra（网关超时/无 usage）未覆盖 | `evaluator_parity.json` extended_cases 9/9 匹配 | 小批中收集真实 infra；必要时补固定样例 |
| R7 | **P1** | 评测耗时：337 题隔离评测实测 77.4s（0.23s/题）；两臂两轮 gate 约 310s，加上 train/rewrite 等仍可接受，但真实网关延迟（历史 S0 14s/题量级）会主导墙钟 | `evaluator_parity.json.timing_337` | 小批实测网关延迟后设墙钟硬上限 |
| R8 | **P1** | A1 格式遵循率只在小批中观察（2 蒸馏 + 1 merge + 1 compose），无统计效力 | `GLM_smallbatch_protocol.md` §6 | 若需要统计，单独批准扩展至 30 次蒸馏 |
| R9 | **P2** | 隔离依赖 host chroot + CAP_SYS_CHROOT + gcc 构建 shim；换环境缺能力时 `SandboxUnavailable` 阻断（fail-closed） | `stage5_os_sandbox.jail_available` | 部署前确认环境能力；不要绕过 |
| R10 | **P2** | 人工恢复需人工：`after_transport`/人为中断后停在 fail-closed 且占用 reserved 额度 | `stage5_manual_recovery.py` | 无人值守需值班 SOP 或授权 policy |
| R11 | **P2** | A0 为 parent-fed，非历史原版；与历史 A0 数字不可直接对比 | `frozen_config.json` fidelity_note | 文档明示；不冒称一致 |
| R12 | **P2** | 输入 token 用 Qwen tokenizer 代理，与 GLM tokenizer 有偏差；`max_reserved_tokens` 用字节 envelope 保守估计 | `budget_recalc.json` | 小批拿真实 usage 后校准 |
| R13 | **P2** | Tokenizer/模板/SHA 冻结后若需修改必须重签；当前冻结含 A1 三模板 + solver 模板 + 旧 REWRITER_SYSTEM + 5 源码 SHA | `frozen_config.json` | 改动走新版本 + 重签 |
| R14 | **P2** | 历史缓存 `s0_cache_val_d5.json` 与 `calls_val_s0.jsonl` 有 20 条 fn-call d5 修正差异；Stage 5 只用 337 legacy 可计分题不受影响 | 口径记录 | 保持 337 口径，不混 fn-call |
| R15 | **P2** | 并发/锁：`flock` 非阻塞；同一 DB 并发启动会 `StopRun` | `stage5_run.locked` | 运行前确认单实例 |
| R16 | **P2** | jail 建于 `outputs/stage5_appsplus_jail_20261216`（JuiceFS）；/tmp 与 /dev/shm 在此环境不持久 | 构建经验 | 保持同一路径或重建脚本；部署时验证 |
