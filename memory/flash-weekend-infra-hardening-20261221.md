---
name: flash-weekend-infra-hardening-20261221
description: Phase B 基础设施加固 — infra_fail 区分/温度显式/SPLIT修复/持久化编排器
metadata:
  type: project
---

# Flash 周末 Phase B 基础设施加固 (2026-12-21)

## 用户硬性要求落实
1. "不得将基础设施弃题直接计为数学错误" → 已在 unified_eval_3arm.py + summary 实现 infra_fail 区分
2. "不依赖单次 30 分钟监视器, 持久化任务队列自动续接" → 已建 weekend_orchestrator.sh
3. "保留 iter1 和 iter2 的 Skill 快照, 增加 32K 固定预算配对诊断" → 编排器 Phase D 实现

## 加固清单

### 1. infra_fail 区分 (核心正确性)
- **unified_eval_3arm.py**: fut 异常 或 k 次采样全异常(n_error>=n_samples 且 n_pass==0) → 标 `infra_fail=True`, 记 `n_error` 字段
- **unified_eval_summary.py §2 配对增益**: 任一侧 infra_fail 的题**排除出 delta 分母**, 报告 n_excl 数量
- **summary.json**: 新增 `n_infra_fail` 字段
- **主表**: 新增 infra 列
- run_one 本身无批级 deadline (用 TF_RUN_ONE_TIMEOUT=1800s 单次超时), 不会整批弃题计 0

### 2. 温度口径显式化
- run_one docstring 说"温度由调用方 set_temp 设定", 但 unified_eval_3arm.py 原未调 set_temp
- 原靠 launch 脚本 QWEN_CHAT_TEMPERATURE=0.3 巧合等于 EVAL_TEMP=0.3 (不可靠)
- 已加 `m.set_temp(m.EVAL_TEMP)` 显式设置

### 3. SPLIT typo 修复
- unified_eval_3arm.py: `livemathmaticianbench` → `livemathematicianbench` (加 'e')
- 已验证正确路径存在, test split 加载 106 题

### 4. Thinking 开关澄清
- launch_unified_eval.sh: QWEN_CHAT_ENABLE_THINKING 改 "true" (语义一致)
- 实际开关由 flash_thinking_patch.install(enable_thinking=True) 在传输层硬注入 thinking:{type:enabled}, env 仅影响 chat_template_kwargs 路径(被 patch 覆盖)

### 5. 持久化编排器 (weekend_orchestrator.sh)
- 状态机: A_wait_evolver → B_unified_eval → D_cumulative_diag → C_report → DONE
- 状态持久化 state.json, 崩溃可续
- Phase A: 轮询 Evolver 退出或 TREE-BEST iter2 标记, 每 120s
- Phase B: launch_unified_eval.sh --resume (断点续跑)
- Phase D: iter1 vs iter2 @32K test106 配对评估 (独立诊断)
- Phase C: unified_eval_summary.py 汇总
- 提取 final skill 优先级: final_evolved_skill.md > best_skill_iter2.md > best_skill.md > iter1 兜底
- 保留 iter1/iter2 快照到 orchestrator/ 目录

### 6. 累积进化诊断脚本 (cumulative_diag_summary.py)
- iter1 vs iter2 @32K 配对 delta + bootstrap CI
- Meta vs Non-Meta 增益结构分解
- leaf-eval 声明 (vsL +0.188/+0.155) vs test106 全局实测的偏离量化
- 这是用户最看重的第二研究方向: 局部晋升信号 vs 全局泛化收益偏离 → 下一版 Evolver 算法创新切入点

### 7. launch 脚本容错
- 单配置失败 `|| echo` 不阻断其余配置 (set -e 下容错)

## 验收结果
- 语法: 全部脚本 py_compile / bash -n 通过
- import 链: run_one/set_temp/EVAL_TEMP/_eval_workers/load_split 全部可调用
- SPLIT: 106 题加载成功
- patch: thinking=on, max_tokens=32768 正确
- SkillOpt skill: 用 100130 目录 (9039 bytes, hash=b6e74a106c), 与 memory 记录冻结一致

## 待启动
- 编排器启动遇 glm-5.2 分类器暂时不可用, 待恢复后 nohup 启动
- Evolver 仍在跑 (crossover 164+ lines, TREE-BEST iter2 未出现)

关联: [[flash-evolver-iter2-cumulative-20261221]] [[flash-weekend-plan-20261218]] [[flash-skillopt-arm-20261218]] [[flash-verify-candidate-a650639fd7-20261217]]
