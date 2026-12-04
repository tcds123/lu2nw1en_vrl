# Pro/GLM SkillOpt 配置就绪 + 0-API dry-run (2026-12-02)

## 触发
执行决策 #2/#3/#7: SkillOpt 配置 + 0 API dry-run 先行, 预算批准后并行执行。Evolver 预算按 #4/#5 重算另行提交。

## 交付 (全部 0 API, 未扩大授权额度)
| 项 | 内容 |
|----|------|
| `configs/appsplus/default_pro.yaml` | deepseek-v4-pro; valfix split; sel=99; 循环内 test 关 |
| `configs/appsplus/default_glm.yaml` | glm-5.2 (同上, 仅 model 不同) |
| `data/appsplus_capped_seed42_valfix/` | train=80 / **val=394 (去坏题3011)** / test=2765; 保序 |
| `docs/xmodel_evolver_budget_v2_20261202.md` | train_n 语义核实 + 覆盖轮换设计 + 重算预算(申请 cap 1392/模型) |

## 关键发现
- **train_n 真实语义** (`tf_skill_optimizer_appsplus.py:1158-1160`): `train_items=fail_items_all[:train_n]` 是**每 iter 从 S₀ 失败池取前 N 的确定性截断 + 无轮换**; 池< N 时"提到 80"无效; 真正约束是 F(真实失败池)。→ v2 设计: train_n=min(80,F) + 覆盖轮换。
- **val 3011 位置修正**: capped val **原序** 3011@idx3, 但 `build_eval_batch` 取 `items[:sel_env_num]` → 任何切片都含 idx3 的 3011。故新建 valfix (去 3011) 才能让 sel=99 干净; 原 capped dir 未动 (冻结)。
- **历史 `test[:300]` 回流**: 已在新配置杜绝 (test_env_num=0, eval_test=false)。
- **SkillOpt 当前无 BudgetGuard 接入**: trainer/scripts 无 reserve 调用; cap 1320 目前是逻辑上限, 无硬封顶 → 运行前须加包装 (§待办)。

## 0-API dry-run 结论 (eval_only --split valid_seen, 每模型 1 题)
- config 解析 OK; valfix split 加载 train=80/val=394/test=2765; initial.md 1797 chars; 8 steps (train80/batch40/acc1/ep4)。
- 端点可达 (非超时), 但 **未注入 API key**: Pro → HTTP **401 缺少API** / GLM → HTTP **403 鉴权**; item agent_ok=false (infra, 非模型失败)。证明: 无 key 时不发有效请求; 有网络但鉴权失败。
- S₀ runner `--check` (Pro/GLM val) 均 sha_ok, valid=394, reuse=0。

## 待批准 / 待办 (阻塞于预算批准)
1. 用户批准 S₀(1296×2) + SkillOpt(1320×2) → 把对应 proposal 由 PROPOSED 改 APPROVED (守护#20 硬要求)。
2. 给 SkillOpt 加 BudgetGuard 包装 (launcher 注入 key via models_aimp.local.yaml→env, 每次 chat_target 前 reserve), 两模型 key 分开注入避免互相覆盖 env。
3. Phase A: Pro+GLM S₀ (Train785+Val394) 并行 → 冻结锚。
4. Phase B: SkillOpt 8 steps 并行 (GLM 小批次验收 + infra 暂停规则)。
5. Evolver 新预算 + 正式 Test 预算另行提交。

## 安全
API key 只经 models_aimp.local.yaml→env; 未打印/落盘; 本段 0 有效 API (仅鉴权失败探测); 未改冻结证据/旧 capped split; 未扩大授权额度。
