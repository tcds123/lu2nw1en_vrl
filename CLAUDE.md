# CLAUDE.md — lunwen 论文项目

## 项目概述

Skill 自进化框架：通过优化上下文空间（prompt/skill/memory 的组合），在不做模型参数梯度更新的前提下引导推理模型行为。核心组件：**evolver 产出 skill → skill 作为 system prompt 被推理模型消费 → 评测打分 → 反馈驱动下一轮进化**。

研究方向：上下文空间进化（见 `docs/` 设计文档和 `agent/b_agent/` 实现）。
核心问题：如何在不对模型参数做梯度更新的前提下，通过优化上下文空间来引导模型行为？

## 内部模型科研调度

遵循 [内部模型科研并发规范](docs/research_model_concurrency.md)：各模型默认 8 并发，按真实配额和正常科研请求的反馈独立调节；不设跨模型合计 12 或启动前额度证明条件。此调度更新不改变已冻结的实验方法、调用/token 预算、数据边界或出站权限。

## 核心框架

```
evolver (tf_global_v2_aime.py) → skill 文件 → 推理模型 (DeepSeek-V3.2 API) → 评测 (pass rate + bootstrap CI) → 反馈 → 下一轮进化
```

- **Evolver**: 主进化引擎，facet_tree 驱动，多算子（expand/overlay/strengthen/facet_edit/crossover），dual_gate 门控
- **推理模型**: DeepSeek-V3.2 API（通过 aimpapi.midea.com），单次生成，无工具/无迭代
- **评测**: 客观 pass rate + bootstrap CI 门控，trunc_gate 为被动防御门

### Phase 2 增强 (Context Curator)

BAgent（自进化 Agent 框架），核心模块在 `agent/b_agent/`:
- `core.py` — BAgent 核心，ReAct 循环 + API 封装
- `skills.py` — SkillLibrary，402 条可进化 skill（YAML frontmatter 格式），带 ATE 因果评分
- `context.py` — ContextBuilder，从 SOUL/Skills/Memory/Tools/Rules 组件化组装 system prompt
- `memory.py` — AgentMemory，长期记忆 + 归因日志 (history.jsonl)
- `skills/` — 402 个 G1~G401.md skill 文件（从 experience_pool.json 导入）
- `SOUL.md` — Agent 角色定义

BAgent 设计哲学：所有 context 组件都可独立进化、独立追踪版本、独立评分。

## 目录结构

| 目录 | 用途 | 关键入口 |
|------|------|---------|
| `agent/` | Agent 系统 | `b_agent/` 自进化 Agent |
| `data/` | 训练/评测数据集 | (gitignore, 不上传) |
| `docs/` | 设计文档 | `phase2_issues.md`, `facet_tree_skill_evolution_design.md` |
| `eva/` | 评测模块 | `tf_global_v2_aime.py` (评测片断), `direction_a_cp.py` |
| `experience/` | 经验提取与管理 | `extractor.py` (从 trace 蒸馏经验), `cache.py`, `score_skills.py` |
| `rl/train/verl1/` | 进化框架主目录 | `custom_reward.py`, `skill_evolution/` (evolver + eval 脚本) |
| `generation/` | (已归档，见 `_archive/`) | Phase 1 B 模型代码生成 |
| `judge/` | (已归档，见 `_archive/`) | Phase 1 C 模型评判 |
| `models/` | 模型权重 | (gitignore) |
| `outputs/` | 评测/进化输出 | (gitignore) 按日期存放 |
| `lunwen/` | Python 虚拟环境 | (gitignore, 不提交) |
| `memory/` | 项目记忆 | 实验记录与关键节点 |

## 关键文件

- `experience/experience_pool.json` — 经验池 (124KB, 401条)，存储蒸馏出的优化经验
- `experience/cache.py` — ExperienceCache，经验池的 JSON 文件存储、语义去重、聚类、ATE评分
- `experience/score_skills.py` — Skill ATE 评分器，消费 trace 日志中的 skills_used 字段
- `rl/train/verl1/custom_reward.py` — 核心奖励/评测函数，含 BAgent 接口、质量检测、单测执行
- `rl/train/verl1/skill_evolution/tf_global_v2_aime.py` — 主进化引擎 (facet_tree + 多算子 + dual_gate)
- `rl/train/verl1/skill_evolution/skill_evolver_aime_v2.py` — Evolver 入口
- `agent/b_agent/ARCHITECTURE.md` — BAgent 技术架构文档
- `agent/b_agent/reference.md` — 12 种前沿 Skill 优化方法对比
- `agent/b_agent/ablation_test.py` — 消融实验脚本

## 关键命令

```bash
# 激活虚拟环境
source lunwen/bin/activate

# 经验提取 — 从 trace 日志蒸馏经验
python -m experience.extractor --trace_dir rl/train/verl1/outputs/log/rollout

# Skill ATE 评分 — 从 trace 日志计算 skill 因果效应
python -m experience.score_skills --trace_dir rl/train/verl1/outputs/log/rollout

# 主进化 (facet_tree)
cd rl/train/verl1/skill_evolution && bash launch_trunc_efl_evolve_v3_cap8192.sh

# 消融实验
python agent/b_agent/ablation_test.py

# 单次评测
python eva/tf_global_v2_aime.py --data ... --skill ...
```

## Phase 2 待解决问题

| # | 问题 | 状态 |
|---|------|------|
| 1 | 准确率线 held-out 泛化信号弱 (~+0.02, CI 宽) | 🟡 需放大信号 |
| 2 | 防截断 skill 自进化不 work（tool mismatch, 已裁决放弃主动进化） | ✅ 已有结论 |
| 3 | Cap sensitivity（8192 vs 16384 不显著, cap=8192 是合理默认值） | ✅ 已有结论 |
| 4 | n=90 evolver 尚未启动（gate 已通过，待解决 split 口径） | 🟡 下一步方向 |

## 已知注意事项

1. **API key 管理**: 代码中多处硬编码了 API key，分别在 `agent/b_agent/core.py`, `rl/train/verl1/interfaces/c_interface.py`, `experience/extractor.py` 等文件中。不要提交到公开仓库。

## 🚨 硬性规则: 实验记录与知识持久化

**本规则具有最高优先级。任何实验过程中遇到的关键问题和关键节点都必须记录到文件，不得仅存在会话上下文中。**

### 两类记录的区分

| 记录类型 | 写入位置 | 内容 |
|---------|---------|------|
| **关键节点** (milestone) | `MEMORY.md` → `memory/` 子文件 | 实验完成/阶段性成果/参数发现/结论 |
| **问题** (issue/bug/障碍) | `docs/phase2_issues.md` | 任何阻碍实验的 bug、报错、根因分析、解决方案 |

### 触发条件 — 遇到以下情况必须立即写入:

#### 写入 `docs/phase2_issues.md` (问题):
- ❌ 任何报错/异常 (API 调用失败、模型 OOM、进程崩溃)
- ❌ 实验结果异常 (分数突降、NaN、全部 0 分)
- ❌ 环境/依赖问题 (key 过期、CUDA 错误、磁盘满)
- ❌ 代码 bug 被发现和定位
- 格式: 按照现有模板追加 (日期、症状、根因、解决方案、教训)

#### 写入 `MEMORY.md` / `memory/` (关键节点):
- ✅ 实验完成 (含完整指标: pass@k, C 评分, 统计检验)
- ✅ 重要发现 (某组显著优于其他, p 值, 效应量)
- ✅ 参数/配置决策 (为什么选了某个参数, 消融对比)
- ✅ 阶段性总结 (新一轮实验开始前的状态快照)
- ✅ 架构决策 (选型、重构方向)

### 执行方式:
1. 每次实验启动前 → 在 `memory/` 下新建或更新对应文件记录启动参数
2. 每次实验完成/中断后 → 汇总结果到 `memory/` 并更新 `MEMORY.md` 索引
3. 遇到任何问题 → 在解决后立即追加到 `docs/phase2_issues.md`
4. **禁止**: 只在对话中汇报结果而不写入文件——下次会话会丢失

### 文件命名规范:
- `memory/` 下的文件用 kebab-case: `ablation-apps-plus-hard.md`, `grpo-step700-status.md`
- 每个文件不超过 200 行，超过后拆分为新文件
- `MEMORY.md` 只做索引 (一行一文件 + 一句话描述)

## 重要注意事项

- API key 在多个文件中硬编码，不要提交到公开仓库
- `data/`, `models/`, `outputs/`, `lunwen/`, `tensorboard_log/` 均在 .gitignore 中
- BAgent 工作目录默认为 `agent/b_agent/`，包含 skills/, memory/ 子目录
- 虚拟环境路径为 `lunwen/`（项目根目录下）

## 当前实验状态

详见 `MEMORY.md` 和 `memory/` 下的具体文件。最近更新:
- 准确率线 Quantity Parsing: AIME24 +0.100 (CI>0 显著), AIME25 held-out +0.019, AIME26 held-out +0.026 (per-seed CI 不跨零)
- 防截断线: 已裁决放弃主动进化，trunc_gate 保留为 passive gate
- Token 预算消融: cap=8192 是合理默认值
- 详见 `memory/aime26-heldout-20261123.md`, `docs/truncation-defense-final-report-20261123.md`

## 下一步方向

> ⚠️ 2026-12-17 维护轮注：**先读**（按顺序）`MEMORY.md` 顶部 10 条 → `for_review/RESEARCH_STATUS.md` → `docs/research_asset_index_20261217.md`（资产/缓存复用）→ `docs/research_stop_loss_20261217.md`（方向止损）。`memory/next-steps.md` 是 **2026-11-24** 的旧计划，大部分已被后续档案取代，仅作历史。
> 当前主线：局部补丁 + 配对回归保护的小范围 pilot（`scripts/skill_local_pilot.py`，12-17 起）；Stage 5 知识积累 A1 在跑；Flash Thinking 研究（RQ1/RQ2）。APPS-Plus 历史正式分数标「历史分数、待复核评分/材料绑定」（round3）。

历史计划：`memory/next-steps.md` 和 `docs/` 下的设计文档。

**2026-12-01 P0 阶段 (APPS-Plus 基线可靠性, 0 API 完成)**:
- P0-1 Flash 完整性复核: 原始 +2.68 pp 保留; 训练失败池 27/27 真实; 剔除全部已知缺陷后 +2.691 pp (p=7.6e-4) → "坏题贡献 75%" 不成立 → `docs/p0_1_flash_integrity_review.md`
- P0-2 统一评测层: `appsplus_eval_runner.py` (`runner_v2_contract_route`) + `appsplus_contract_oracle.py` + 回归夹具
- P0-3 扩容: 保持 2:1:7 seed42 不重切分; 取消 train 80 截断 + val 覆盖 395; 静默截断三处待修 → `docs/p0_3_train_val_expansion_recommendation.md`
- P0-4 D4 门控证据层预注册 (M1~M4, 只更严) → `docs/d4_gate_evidence_preregistration.md`
- P0-3 后续: 710 新增 train 契约审计 (0 坏题) + val395 S₀ runner (复用 100 道 65/99 PASS); Issue #152 发现 split 原文件 test_code 未 truncate → 复判须先 `truncate_test_code`
- train_n/max_pool 预注册 `docs/p0_train_n_maxpool_preregistration.md`; 下一轮分阶段 API 预算 `docs/next_round_api_budget.md`
- 问题清单: `docs/phase2_issues_202611.md` #28a~#28h, #146, #151, #152; 里程碑: `memory/p0-baseline-reliability-20261201.md`, `memory/p0-val395-s0-runner-20261201.md`
