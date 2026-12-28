---
name: glm-fix-and-task5-status-20261225
description: Task5 GLM修复 — install_stream_patch模块名错误已修(launch_glm_skillopt+evolver); Pro Evolver继续后台; GLM待API恢复+冒烟
metadata: type: project
---

# Task 5: Pro & GLM 状态 (2026-12-25)

## GLM 修复 (已完成代码修复, 待 API 恢复 + 冒烟)

**根因**: `launch_glm_skillopt.sh:67` 和 `launch_glm_evolver.sh:71` 写 `from qwen_stream_patch import install_stream_patch`, 但模块文件实际是 `scripts/xmodel_skillopt_patch_stream.py` (无 `qwen_stream_patch.py`). ImportError 导致 GLM SkillOpt/Evolver 臂瞬时崩溃.

**修复**: 两处改为 `from xmodel_skillopt_patch_stream import install_stream_patch` (已验证可导入). `glm_thinking_off_patch.install()` 同样可导入.

**待办**:
1. GLM API 恢复后做 1 题冒烟 (curl 探测 + gold 加载验证), 避免重蹈 10h 全跑 0 分
2. 冒烟通过后恢复 GLM 三臂 (S₀/SkillOpt/Evolver)
3. 修复编排器 3c/3d 瞬时崩溃的 false-DONE 标记
4. Flash Evolver-AR 优先, GLM 修复在 AR 评价等待时做 (现已完成代码修复部分)

**GLM 配置**: aimp-glm/v1 路由, Thinking OFF, 16K (GLM enable_thinking 字段有 bug, 用 OFF 基线). launch_glm_arm.sh (S₀ 臂) 正常, 仅 SkillOpt/Evolver 臂曾因 import 崩溃.

## Pro Evolver (继续后台, 不中断)

PID 91404, 12-24 启动. Pro API ~50 req/hour, 极慢. 截至 12-25 仍 in Iter1/2 候选生成. gate_trace=0 (无候选晋升), tree=2. Flash/Pro 用不同 API 路由不冲突. 产物在 `rl/train/verl1/skill_evolution/outputs/flash_thinking_study_20261216/pro_3arm/evolver_run/` (相对路径陷阱, 非项目根).

## 优先级

Flash Evolver-AR (P0) > GLM 三臂恢复. GLM 代码修复已完成, API 冒烟待 AR 评价窗口.

相关: [[task1-parent-audit-20261225]] [[pro-skillopt-complete-20261224]]
