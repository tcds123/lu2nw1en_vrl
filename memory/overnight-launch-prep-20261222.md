---
name: overnight-launch-prep-20261222
description: 整夜编排系统准备 — 四阶段脚本就绪, Flash ON完成OFF进行中, Pro/GLM启动脚本+deadline修复+GLM iter1放弃根因+V3.2协议差异已记录
metadata:
  type: project
---

# 整夜自主科研编排系统准备 (2026-12-22)

## 整夜编排器 (已就绪, 待启动)
- **脚本**: scripts/flash_study/overnight_orchestrator.sh
- **状态机**: state.json, 四阶段 P1_flash_finish → P2_pro → P3_glm → P4_crossmodel → DONE
- **进程锁**: orchestrator.lock (防重复启动)
- **断点续跑**: 每阶段完成写 state, 崩溃重启从上次 phase 继续
- **进度日志**: outputs/flash_thinking_study_20261216/overnight/progress.log

## 各模型启动脚本 (全部就绪, 语法验证通过)
| 脚本 | 用途 | 路由 | Thinking | 预算 |
|------|------|------|----------|------|
| launch_pro_arm.sh | Pro test106 评估 | llm-openai-api | thinking.type ON | 32K |
| launch_pro_skillopt.sh | Pro SkillOpt | llm-openai-api | thinking.type ON | 32K |
| launch_pro_evolver.sh | Pro Evolver (deadline=0) | llm-openai-api | thinking.type ON | 32K |
| launch_glm_arm.sh | GLM test106 评估 | aimp-glm/v1 | enable_thinking OFF | 16K |
| launch_glm_skillopt.sh | GLM SkillOpt | aimp-glm/v1 | enable_thinking OFF | 16K |
| launch_glm_evolver.sh | GLM Evolver (deadline=0+落盘) | aimp-glm/v1 | enable_thinking OFF | 16K |

## ★ deadline 弃题修复 (用户要求, 统一协议)
- **问题**: EVAL_DEADLINE_S=5400 导致长推理难题被弃 → gate 信号偏向易题 → 评价偏差
- **修复**: 所有 Pro/GLM evolver 脚本设 `EVAL_DEADLINE_S=0` (禁用批级 deadline)
- **Flash OFF 评估**: 已用 deadline=0 (unified_eval_3arm.py 不设 deadline)

## ★ GLM iter1 放弃根因 (已查明)
- **不是候选没过门**: 12-14 iter1 三个 facet 都 PROMOTE 了 (OC +0.230 CI+0.131, TP +0.268 CI+0.178, Hypotheses +0.249 CI+0.164)
- **根因**: 进程被中止/未落盘 — gate_trace 13 条全 iter1, 但无 best_skill_iter1.md checkpoint 落盘
- **12-15 快照**: "worker 存活但无 iter1 checkpoint, 旧登记进程死亡"
- **可能原因**: ① RPM 冲突 (历史 ABORTED_RPMconflict) ② 人为中止 ③ 落盘 bug
- **修复**: launch_glm_evolver.sh ① RPM=8 不冲突 ② deadline=0 ③ 确保落盘 (回退从 gate_trace 提取 TREE-BEST)

## ★ V3.2 Thinking 状态与协议差异 (用户强调: 同 facet_tree ≠ 协议等价)
- **V3.2 evolver runE (11-26~12-07)**: tf_global_v2_math.py:111 默认 `reasoning_effort=None` → **可能 Thinking OFF**
  - s0_cache 只存 pass_rate, 无 reasoning_content 字段 (与 Flash Phase B 不同)
  - configs V3.2 无 reasoning_effort 设置
- **V3.2 thinkgate (12-15 探针)**: reasoning_effort=high, 32K, reason_chars 31K~69K → Thinking ON
- **结论**: V3.2 历史三臂 (runE) 的 Thinking 状态**不确定/可能 OFF**, 与 Flash Phase B (确认 ON) **协议不等价**
- **跨模型对比须注明**: V3.2 用 reasoning_effort (aimp-deepseek/v1), Flash/Pro 用 thinking.type (共享网关), 实现不同
- **V3.2 不重跑** (用户要求保留历史), 但报告中标注协议差异

## unified_eval_3arm.py 路由适配修复
- 新增 `--route {flash,glm}` 参数
- GLM 路由不装 flash_thinking_patch (thinking.type 对 aimp-glm 无效), 用 QWEN_CHAT_ENABLE_THINKING=false
- Flash/Pro 路由装 flash patch (thinking.type)

## 当前实验状态 (16:55)
- **Flash ON**: ✅ 九配置全完成 (106×9)
- **Flash OFF**: 🔄 S0 完成(106) → SkillOpt 进行中(17/106) → Evolver 排队
- **整夜编排器**: PID 56558 运行中, Phase 1 等 OFF 三臂完成
- **auto_link_off**: 自动衔接工作正常 (S0完成自动启动SkillOpt)

## 准备阶段发现并修复的 4 个关键 bug (全部持久化到 phase2_issues.md)
1. **EVAL_DEADLINE_S 硬编码**: skill_evolver_math_f.py:96 不读 env → 改为读 env + 0转None
2. **timeout=0 立即超时**: concurrent.futures timeout=0≠None → 0 转 None 才禁用
3. **SkillOpt config 结构不匹配**: 凭想象构造 → 改为基于真实 baselines 模板 + _base_ 继承
4. **SkillOpt 缺 thinking patch**: 用 xmodel_skillopt_launch.py 不装 patch → 重写为独立 heredoc + runpy (仿 launch_skillopt_flash.sh); GLM 补 glm_thinking_off_patch (顺序: stream 先 thinking-off 后)

## 跨模型分析 (Phase 4)
- scripts/flash_study/crossmodel_analysis.py 就绪
- 汇总 V3.2(历史) + Flash(Phase B) + Pro(Phase 2) + GLM(Phase 3)
- 输出: overnight/crossmodel_report.md + .json
