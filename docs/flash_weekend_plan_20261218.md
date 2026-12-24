# 周末科研实验自动执行计划 (2026-12-18 → 12-21)

> 持久化主计划文件。上下文压缩后从这里恢复执行状态。

## 总目标
完成 Flash Thinking 三臂实验，形成完整、可信、可复现的研究结果。

## 执行状态追踪

### Phase A: Evolver 运行 (12-18 → ~12-20)
- [x] SkillOpt 完成: best_skill.md 冻结, test106=0.5566
- [x] 候选 a650639fd7 独立核实: Δ=+12.68pp CI=+0.033
- [x] RQ1/RQ2 完成
- [ ] Evolver iter1 完成 (3 facet 全判定, TREE-BEST=a650639f)
- [ ] Evolver iter2 完成 → 冻结最终 evolved skill
- 当前: Evolver PID 88533, iter1 global rescore 收尾中, iter2 未启动
- 预估: iter2 ~40h, 完成约 12-20 上午

### Phase B: 三臂统一评估 (Evolver 完成后自动衔接)
- [ ] 冻结三臂 Skill: S₀(initial.md) / SkillOpt(best_skill.md) / Evolver(TREE-BEST iter2)
- [ ] test106 × {16K, 32K, 64K} × {S₀, SkillOpt, Evolver} = 9 配置
- [ ] 统一脚本: scripts/flash_study/unified_eval_3arm.py (待准备)
- [ ] 断点续跑: 每配置每题完成后存 cache, resume 跳过已完成
- [ ] 不据 test106 结果反向修改 Skill

### Phase C: 结果分析 + 报告
- [ ] 三臂准确率、配对增益、bootstrap CI
- [ ] 预算-性能-Token 效率曲线 (16K/32K/64K)
- [ ] Evolver 各轮进化收益 + 题型分解 (Meta/Non-Meta)
- [ ] Deadline 弃题偏差、实验局限、正式实验建议
- [ ] 区分: 短轮画像产物 (当前 deadline 有问题的) vs 修正后正式产物
- [ ] 最终报告: docs/flash_thinking_research_report.md

### Phase D: 跨模型扩展 (Flash 完成后)
- [ ] 修正 deadline/调度问题 (EVAL_DEADLINE_S → None/大幅提高)
- [ ] 验收评估协议
- [ ] DeepSeek-Pro: 从 S₀ 独立完成 SkillOpt + Evolver + 统一测试
- [ ] GLM-5.2: 同上
- [ ] V3.2: 视进度
- [ ] 各模型独立从 S₀ 出发, 保证对照公平
- [ ] 复用已验证产物, 避免重复计算
- [ ] 重点: Evolver 跨模型有效性、稳定性、计算效率

## 无人值守运行规则
1. 持久化监控每 30min 检查, Monitor 到期自动 re-arm
2. Evolver EXITED 事件 → 自动衔接 Phase B (提取 skill + 启动统一评估)
3. 临时故障自动重试, 优先断点恢复, 不重复启动进程
4. 持续停滞/协议异常/数据错误 → 保留现场 + 报告 + 记 memory/issues
5. 不因追赶时间降低标准, 不擅自扩展范围
6. 周末结束输出完整进度/结果/产物路径/剩余任务; 未完成则安全续跑
7. 核心原则: 自主执行、连续推进、科学严谨、结果导向

## 关键产物路径
- S₀: outputs/flash_thinking_study_20261216/s0/
- SkillOpt: outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md
- Evolver: outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/
- 候选核实: outputs/flash_thinking_study_20261216/candidate_verify/verify_a650639fd7_v2/
- 统一评估: outputs/flash_thinking_study_20261216/unified_eval/ (待创建)
- 报告: docs/flash_thinking_research_report.md (待创建)

## 恢复指令 (上下文压缩后)
1. 读本文件了解计划状态
2. 读 MEMORY.md 最新条目了解已完成结果
3. 检查 Evolver 进程: `ps -p 88533` 或 `pgrep -f run_f`
4. 如果 Evolver 还活着 → 继续监控 (Monitor re-arm)
5. 如果 Evolver 已退出 → 提取 skill → 启动 unified_eval_3arm.py
6. 如果 unified_eval 已完成 → 生成报告
7. 如果 Flash 全完成 → 修正 deadline → 启动跨模型

## 关键工程注意事项
- max_tokens: 必须在 import qwen_backend 前设 QWEN_CHAT_MAX_TOKENS env (单例 import 时锁定)
- exec_timeout: Flash Thinking 需 ≥1800s (default 300 导致 all-zero)
- EVAL_DEADLINE_S=5400: 导致大规模弃题, 正式实验需移除/提高
- flash_thinking_patch.install(qwen_backend): 注入原生 Thinking
- 路由: llm-openai-api 共享网关 + deepseek-v4-flash + thinking:{type:"enabled"} + 流式
