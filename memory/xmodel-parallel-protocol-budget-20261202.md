# Pro/GLM 并行: 三方法协议 + 预算提案就绪 (2026-12-02, 0 API, 待批准)

## 触发
用户指令: Pro + GLM 并行, Flash 暂缓; 立即完成协议及预算准备, 预算批准后尽快并行实测, 不再加离线审计。本轮目标 = Pro/GLM 完整三方法 (S₀/SkillOpt/Evolver) 结果。

## 交付物 (全部 0 API)
| 文档 | 内容 |
|------|------|
| `docs/xmodel_unified_protocol_20261202.md` | 统一 manifest (Train785=785 live / Val394=394 live / Test2765; 坏题 train{1333,5199,5743,6090,7413} val{3011}) + evaluator v2 sha (6c3e5744…/a5d40b7f…/b01ddbf6…) + 判定协议 (stdin 3-majority / fncall single / hard_v1 对照) + infra≠模型失败 + 复用策略 (同模型 S₀ 共享, 跨模型/跨口径不复用) |
| `docs/xmodel_skillopt_fair_protocol_20261202.md` | 公平对照: 同 initial.md sha 40c8886c… / 同 Train785(capped80) / sel=Val99 排除坏题3011 / 最终 Test2765 独立冻结; **修复历史 test[:300] 回流 + sel 含3011 重叠** → 循环内不碰 Test; 8步(40 train+99 sel+analyst/merge/rank), 预注册 预算/选择(argmax val99 hard)/停止 |
| `docs/xmodel_budget_20261202.md` | 分模型分阶段预算, S₀ 复用; 2594 cap 只够 S₀ 结论 |
| `memory/xmodel-failure-pool-design-20261202.md` | #23 失败池: 各模型自身 Train785 真实 fail (剔 infra/坏题/不可判), Val 失败禁回流 |

## 预算提案 (status PROPOSED_AWAITING_APPROVAL)
`outputs/rq3/xmodel_budget_20261202/budget_xmodel_*.json`,
S0 1296×2 / SkillOpt 1320×2 / Evolver 1580×2 / Test 3318×2 = **总计 cap 15028 calls** (live 计划 ~13140)。
per-call 按实测 2790 tok 校准; 单价按账单不编造。

## 关键发现
- 旧 Pro/GLM S₀ 是 capped80 / val100 子集 + v1 evaluator + 大量 infra (GLM val 34/100 infra) → **不可作新版锚**, 须全量重跑 (v2)。
- skillopt `valid_seen→val` / `valid_unseen→test`; 历史 sel=val 文件序前100 (3011 在第4位 idx3), test 评测用 test 文件序前300 → 新协议 sel 用 val 去 3011 的 99 题, 循环内关闭 test 评测。
- runner `scripts/p0_xmodel_s0_runner_v2.py --check`: pro/glm × train/val 全 `sha_ok`, valid 785/394, reuse=0。

## 下一步 (待用户批准预算)
1. 新建 skillopt `default_pro.yaml` / `default_glm.yaml` (sel 99 / 循环内 test 关) + 0 API dry-run。
2. Phase A: Pro+GLM S₀ (Train785+Val394) 并行 → 冻结锚。
3. Phase B: SkillOpt + Evolver (各模型自身失败池) 并行。
4. Phase C: 三方法冻结 → Test2765 一次 (反馈封存) → 配对比较 + 报告。

## 安全
API key 只经 configs/models_aimp.local.yaml→env; 不发任何请求直至用户批准; 不改冻结证据; 不重跑 295 道旧 val。
