# Stage 5 付费启动前独立授权清单（3 项 P0；均未授权，当前 NO-GO）

冻结基线：`FREEZE_MANIFEST_20261216.json`（64 个文件 SHA-256，manifest SHA 见 `FREEZE_MANIFEST.sha256`）。以下 3 项各需**单独书面授权**；任何一项未获授权，Stage 5 付费启动维持 NO-GO。

## A. GLM 真实网关 live binding 及 22 次小批协议验证

| 项 | 内容 |
|---|---|
| 授权对象 | 建立真实 GLM 网关 live 路由绑定（不改 `fixture://glm` 离线 fixture），并执行 22 次（attempts 上限 32）小批协议验证 |
| 现状 | `stage5_run.run` 只接受 `mode=offline-fixture`、`route=fixture://glm`、`paid_authorized=false`；无 live transport 实现 |
| 最小范围 | 2 道 Train 题 + S0；roles: parent 2, rewrite 8 (2×4 slots), train 8 (2×4), distill 2, merge 1, compose 1 = **22 逻辑调用**；无 gate/audit/ablation；不含 Test、不含 Val 全量 |
| 预算上限 | attempts ≤ 32（solver 类一次重试）；输出 token cap 上界 **205,704**；`max_reserved_tokens` 建议 ≤ 2,000,000；墙钟 ≤ 30 分钟 |
| 成功判据 | ① 每条响应 model 回显 ∈ response_models 且为 glm-5.2；② enable_thinking=false 生效（reasoning_content 空）；③ usage 含 prompt_tokens/completion_tokens；④ finish_reason 记录且 length 率 ≤10%；⑤ 落盘 22 条 request/response 摘要与 SHA；⑥ A1 JSON/Patch 样例解析统计（distill 2/merge 1/compose 1 观察值，不作统计推断） |
| 失败停止条件 | 任一：模型回显不符 / reasoning_content 非空 / usage 缺失 / finish_reason=length 超 10% / 任何 5xx 或超时后无法确认计费 / 字节超限 / 墙钟超限 → 立即停止，剩余不跑，写失败回执 |
| 未授权前 | 不得调用任何 API；不得修改 `fixture://glm` 或 `paid_authorized` 以绕过检查 |

## B. GLM-5.2 实际单价及完整预算核算

| 项 | 内容 |
|---|---|
| 授权对象 | 提供 GLM-5.2（via aimpapi.midea.com/t-aigc/aimp-glm/v1 或 live 路由）实际输入/输出单价（元/百万 token）或账单口径 |
| 现状 | 仓库无单价；`BUDGET_FINAL.md` 只给 token/attempt 上界与金额敏感性公式，未编造金额 |
| 需确认的硬上限 | 主计划 `max_attempts` = 4,830（无重试）/ 8,252（一次 solver 重试）；`max_reserved_tokens` 按真实 manifest 与 tokenizer 冻结；输出 cap 上界 72.14M（含消融）/ 128.21M（含重试）；输入代理 6.26M（Qwen tokenizer，非 GLM） |
| 输出 | 签核后的金额预算、单价假设、重试预算是否批准（3422 次分配：train 1120 / parent 280 / gate 1348 / ablation 674） |
| 未授权前 | 不启动付费调用；不得把 cap 上界当实耗；不得自行假设单价 |

## C. 主机侧网络隔离策略确认

| 项 | 内容 |
|---|---|
| 授权对象 | 确认/部署主机侧网络策略：评估沙箱 jail 内已由 seccomp 阻断所有 socket（AF_INET/INET6/UNIX/NETLINK/raw；子进程继承；无 shim fail closed），但 chroot 本身不隔离网络，ops 层仍需主机防火墙/网关白名单 |
| 需确认 | jail 进程不得有出网能力（除明确网关白名单）；评测子进程不允许访问 host 服务与其他实验目录（jail 内已不可见 `/data`、`/home` 等）；`STAGE5_NONET=1` 与 shim 路径不可被环境覆盖 |
| 证据 | `network_isolation_acceptance.json/.log`（14 项探针）、`test_stage5_os_isolation.py` 7/7 |
| 未授权前 | 不部署、不改主机网络策略；不以“seccomp 已挡”替代主机侧确认 |

## 授权后流程

1. 逐项获得书面授权 → 更新本清单状态（未获批项保持 NO-GO）。
2. A + B 齐备后可做 22 次小批；小批通过并留存回执后，另行提交 Stage 5 主实验（A0/A1 两轮）启动申请。
3. 主实验授权前：不启动 A0/A1、不补跑 Pro、不扩大训练池、不读取/修改 Test。
