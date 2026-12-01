# Run E 实现设计 (2026-11-28)

- 依据: `docs/skill_evolver_algorithm_spec_v1.md` (算法级规范) + `memory/design-drift-audit-final-20261127.md` (审计)
- 代码: `rl/train/verl1/skill_evolution/skill_evolver_math_e.py` (独立版本, 不影响 B/D 冻结版)
- 验收: `rl/train/verl1/skill_evolution/acceptance_test_e.py` (T01-T08 Mock, 37 项全过)

## 定位 (spec §5.3)

Run E = **论文完整方法候选** = 原始设计的恢复与未完成能力的补全 (非回滚 9 月, 非新增机制).
- A/B/C/D = 部分实现或机制对照
- E = 完整方法; 若能力本属原始设计, 论文如实标注, 不宣称新发明

## 当前实现映射

| 能力 | 编号 | B/D 冻结版状态 | E 修改 | 代码位置 (E 版) |
|---|---|---|---|---|
| expand 攻 meta | O02 | L760-764 无条件 meta-skip | 默认解除, `--legacy_meta_skip` 保旧 | `find_uncovered_type_for_expand` (L747, 新增 legacy_meta_skip 参数) |
| 跨轴继承新段 | O05 | global_inherit 排除第5段 (L3065) | `--dynamic_registry` 继承已晋升新段 (I03) | L3058-3088 (inherit 块) |
| facet 涌现 | O03 | 从未实现 (emergence OFF) | flag 注册, 覆盖驱动路径待 smoke 验证 | `--facet_adaptive` (flag 注册, 完整逻辑待补) |
| 合并淘汰 | O06 | 从未实现 | flag 注册, 待实现 | `--merge_prune` (flag 注册, 完整逻辑待补) |
| 统计门控 | — | paired/CI/veto/pool_filter | 保留 (优势) | 不变 |

## 已完成修改 (2026-11-28)

### W05: 解除 expand meta-skip (I06, 核心算法变更)

**根因**: v2 在 `find_uncovered_type_for_expand` L760-764 无条件 `if lbl==meta_lbl: continue`, 是为修 v1 expand 攻 meta 致 -0.07 退步. 但退化成"一次候选级负收益 → 类别级永久禁令" (审计终稿研究逻辑错误2). 11 月 LiveMath 98% 失败是 meta, S₀ meta pass 仅 8.6% = 最大优化空间, 但 expand 被饿死.

**E 修复**:
- `find_uncovered_type_for_expand(counts, section_keys, legacy_meta_skip=False)`: 默认不跳 meta. expand 对所有合法失败类型 (含 meta) 判覆盖, 未覆盖 → 生成新模块候选.
- `find_covered_failing_type(..., legacy_meta_skip=False)`: 同口径, strengthen 也能加固 meta 专段.
- `--legacy_meta_skip` flag (默认 off): on = 字节复现 v2 旧跳 meta 行为 (B/D ablation 对照).
- 质量保障: paired_rescore + CI>0 + veto + pool_filter 门控拒绝负收益候选 (非类别预禁). meta 的覆盖签名已存在 `_TYPE_COVERAGE_SIG[FAILURE_FOCI[5]] = ("meta", "stronger result", "strongest provable")`.
- self_test 更新: (j) expand targeting 双路径 (E 选 meta / legacy 选 regularity) + (q3) covered-failing 双路径.

### W04: Dynamic Slot Registry — 继承已晋升新段 (I03)

**根因**: global_inherit (D) 只继承 leaf 拥有的轴, 排除 best_node 中 expand 长出的第5段 (L3065 `_excluded`). → 跨轴编辑时已晋升新模块静默丢失 (I03 违规: 无关局部编辑意外丢失已晋升模块).

**E 修复**:
- `--dynamic_registry` (默认 off, 零回归): on 时, 继承块把 best_node 独有的已晋升新段 (内容非空) 也带进 sampled_parent.slots.
- ⚠️ **依赖**: `--dynamic_registry` 仅在 `_inherit_active=True` (即 `--global_inherit` 也 on) 时触发. E launch 脚本同时传 `--global_inherit --dynamic_registry`.
- 后续 facet_edit_guard 仍只编辑目标轴 ax 段, 非目标段 (含继承的新段) 逐字节不变 — 但现在非目标段含继承的新段, 不是 S₀.
- 日志区分: `✅ inherit DYN-REGISTRY` (继承新段) vs `⚠️ inherit 排除` (旧行为限制).

### W08: 算法级验收测试 (Mock 层, T01-T08)

`acceptance_test_e.py` (37 项全过, 零 API):
- T01 自主发现: E 默认发现 meta 缺口 (非人工注入), legacy 跳 meta
- T02 候选生成: 新段解析 4→5, guard 防膨胀/防冲突
- T03 多策略: 去重 (md5 相同跳过), 真差异化
- T04 正确晋升: 正/负/边界/陈旧基准
- T05 动态注册: 新段进 best_node.slots, 序列化可恢复
- T06 跨轴继承: 旧行为丢 meta (I03 违规), E DYN-REGISTRY 保留
- T07 组合: overlay carry-forward meta + donor 嫁接
- T08 合并淘汰: 轴停用 ≠ 模块删除
- 跨能力: B/D vs E 可区分 (I10), 第五段不静默丢失

**§7.4 判据**: Mock 通过 = 工程路径正确, **不等于自主发现成功**. 真实 API 验收见 W10 smoke.

## 待完成 (按优先级)

| 项 | 状态 | 说明 |
|---|---|---|
| W05 expand meta-skip | ✅ 完成 + 验收 | 核心算法变更 (I06) |
| W04 dynamic_registry 继承 | ✅ 完成 + 验收 | I03 修复 |
| W06 facet_adaptive 涌现 | ✅ 完成 + 验收 | 覆盖驱动 facet emergence (O03), Mock T01b |
| W07 merge_prune | ✅ 完成 + 验收 | 算子I 删段竞争评估 (O06), Mock T08b |
| W08 Mock 验收 T01-T08 | ✅ 50 项全过 | 全 E 能力 Mock 验证 |
| W10 E smoke (真实 API) | ⏳ 待 B 释放 API | 1 轮 6k calls, 保守 (核心 W04/W05) |
| W11 E full run | ⏳ 待 smoke 无 blocker | 6 轮 60k calls, 全能力 (W04-W07) |

## E 启动脚本

`launch_livemath_runE_v32.sh {smoke|full}`:
- smoke: 1 iter, 6k calls, 2h, expand_candidates=2 — 核实 discovery/expand/registry/overlay/eval 链路
- full: 6 iter, 60k calls, 36h, expand_candidates=2 — 周末重点
- 保留: paired_rescore / pool_filter / subset_admit / veto (B/D 优势)
- 新增: `--dynamic_registry` (不传 `--legacy_meta_skip` = 默认解除 meta-skip)
- test-blind: 只用 select=train+val=71 搜索
- 独立启动: 从 S₀ (initial.md), 不人工设 B/D 最佳为起点
- 配置 + 代码 hash 自动落盘 `e_config.json`

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| expand 攻 meta 重现 v1 -0.07 退步 | paired/CI/veto 门控拒负收益候选 (非类别预禁); 负候选进 archive 作交叉素材但不夺 best |
| dynamic_registry 继承新段使 skill 变长 | max_tokens=2048 不放宽 (spec §4.2); 段数上限 section_expansion_guard max_sections=10 |
| E smoke 无晋升被误判工程失败 | spec §8.4: 不以正增益为 full run 前提; 工程正确即可启动 |
| facet_adaptive/merge_prune 未完整实现 | flag 注册但默认 off; smoke 不依赖; full run 也不开 (先用已验证的 W04/W05 能力) |

**关联**: [[skill_evolver_algorithm_spec_v1]] (规范) / [[design-drift-audit-final-20261127]] (审计) / [[mathline-weekend-execution-20261128]] (账本)
