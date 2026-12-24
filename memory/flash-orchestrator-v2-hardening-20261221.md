---
name: flash-orchestrator-v2-hardening-20261221
description: 编排器 v2 加固 — Phase A 三重验证/Phase B infra_fail 补测/偏离口径修正/Phase E 跨模型
metadata:
  type: project
---

# Flash 编排器 v2 加固 (2026-12-21 14:18)

## 用户三点反馈落实 + Phase E 新增

### 1. Phase A 完成条件: 三重验证 (进程退出 ≠ 实验成功)
- 旧版: 进程退出即提取 skill → 可能提取到不完整产物
- 新版: 三重验证缺一不可
  - 验证1: TREE-BEST iter2 标记存在 (grep launch.log)
  - 验证2: final skill 文件落盘 (file exists)
  - 验证3: 哈希校验通过 (sha256 可算, 非空)
- 验证失败 → phase=A_FAILED, 等待人工介入, 不进 Phase B
- trace 落盘稳定检查: 改为检查"1min内无trace修改"(3轮), 非仅 crossover_val

### 2. Phase B 评估完整性: infra_fail 优先补测
- 旧版: 统一评估一轮, infra_fail 题直接排除
- 新版: 两轮
  - 轮1: 全量统一评估 (--resume 断点续跑)
  - 轮2: `infra_fail_retest.py` 扫描 infra_fail 题, 用 `--items` 白名单同口径补测
- 补测后仍失败的 → 保留记录, **报告须披露实际配对样本数**
- 理由: 排除困难题会引入选择偏差 (被弃题截断率 2.8× 于未弃题)
- unified_eval_3arm.py 新增 `--items` 参数 (逗号分隔题 id 白名单)

### 3. 局部-全局偏离分析: 口径修正
- 旧版: 直接拿单候选 leaf delta 减最终融合 skill 的全局收益 → 口径错配
- 新版: 明确区分两种口径
  - 【口径B 迭代级】(本诊断做): iter1 skill vs iter2 skill, 在 Meta/Non-Meta/test106 子集上的 delta 差异 → 量化"诊断子集 vs 全集"选择偏差
  - 【口径A 候选级】(留作后续): 同一候选 vs 同一父本, leaf-eval vs test106 → 需对单候选单独跑 test106
- 第4节重写: 4a test106全集 delta / 4b Meta子集 / 4c Non-Meta子集 / 4d leaf-eval声明(参考,不可直接相减) / 4e 选择偏差量化
- caveat 明确写入: "候选对象/评估集均不同, 不可直接相减"

### 4. Phase E: 跨模型扩展 (Pro, GLM-5.2)
- 位置: 状态机末尾, C_report → E_crossmodel → DONE
- 前提: Flash 报告验收 (需 `touch flash_report_accepted.marker` 标记文件)
- 修正协议: EVAL_DEADLINE_S 5400s → 大幅提高/禁用 (Flash 暴露的 deadline bias)
- 每个模型独立从 S₀ 出发, 复用 Flash 验证过的脚本基础设施
- 专注 Evolver 跨模型有效性/稳定性/效率
- Phase C 增加验收清单 (4 项确认后才推进 E)

## 用户的额外洞察
- crossover 第一个组合未通过晋升 = 正常且有价值的结果
- "独立有效的策略并不必然具有可加性" → Skill 知识的协同与干扰 = 新研究问题
- 这与局部-全局偏离问题相关: 合并后的全局收益 ≠ 各候选局部收益之和

## 编排器重启
- 旧编排器 PID 59388 (旧代码, 单一退出条件) → SIGTERM 停止
- 新编排器 PID 69833 (三重验证 + 轮2 + Phase E) → 从 state.json A_wait_evolver 续接
- Evolver PID 88533 未受影响 (4天19h, CPU 1%, diag 阶段)

## 文件改动
- `scripts/flash_study/weekend_orchestrator.sh` — Phase A 三重验证 + Phase B 轮2 + Phase C 验收清单 + Phase E
- `scripts/flash_study/unified_eval_3arm.py` — 新增 --items 白名单参数
- `scripts/flash_study/infra_fail_retest.py` — 新建, infra_fail 题补测
- `scripts/flash_study/cumulative_diag_summary.py` — 第4节口径修正 (迭代级 vs 候选级)

关联: [[flash-weekend-infra-hardening-20261221]] [[flash-evolver-iter2-cumulative-20261221]] [[flash-three-arm-skill-comparison-20261221]]
