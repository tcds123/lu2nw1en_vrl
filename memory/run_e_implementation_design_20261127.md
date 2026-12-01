
## W13 预检: meta 段名通过 section_expansion_guard (11/28 04:11)

**验证**: E 的 `section_expansion_guard` 对 4 种 meta 段名全部接受 (guard_ok=True), 生成 5 段结构:
- "Meta-Option Decision Procedure" ✅
- "Meta-Options: Stronger Result Analysis" ✅
- "Strongest Provable Statement Selection" ✅
- "Meta-Option Strategy" ✅

**意义**: meta 段名无 guard 级阻碍. E 的 expand→meta 路径工程完全打通:
1. find_uncovered_type_for_expand 选 meta (W05, 默认不跳) ✅
2. LLM 生成 meta 段 (EXPAND_SYSTEM prompt 含 target_type=meta) ✅ (API 行为, smoke 验证)
3. section_expansion_guard 接受 meta 段名 → 5 段候选 ✅ (本次验证)
4. paired_rescore 评估 → CI>0 则晋升 → best_n_sec 4→5 (smoke 验证)

**对照 B**: B 的 expand 也走同样 guard, 但 L760-764 meta-skip 使步骤1选非meta → 永不生成 meta 段. E 仅步骤1不同 (解除 skip), 后续路径相同.

**SkillOpt 对照**: SkillOpt v0002 的 meta 段名 = "Meta‑Option Decision Procedure" + "Meta‑Option Strategy for 'Strongest Provable' Questions" — 与本验证测试的段名高度一致, 说明 E 若晋升将得到与 SkillOpt 类似的结构.

## W13 预检: E 的 meta 双路径 + W06/W07 依赖 (11/28 05:01)

### E 处理 meta 的两条独立路径

| 路径 | 机制 | 触发条件 | 产出 | 依赖 |
|------|------|---------|------|------|
| 路径1: expand→meta模块 | W05 解除meta-skip | 每 iter (expand_every=1) | Skill 新增 meta 段 (结构 4→5) | CI>0 才晋升 |
| 路径2: facet_adaptive→meta搜索轴 | W06 覆盖驱动涌现 | gen≥2, 失败频次≥3, 现有轴未覆盖 | 新 facet leaf (搜索方向, 非文本模块) | 独立于 expand 晋升 |

**关键**: 路径2 独立于路径1 的成功. 即使 meta expand 一直 CI<0 (结构保持 4 段), facet_adaptive 仍会创建 meta 搜索轴 (因 meta 频次 8≥3 且现有 OC/TLP/Hyp 轴名不含 meta 签名). → E 至少能通过搜索轴探索 meta, 而 B 两条路径都没有 (expand 跳 meta + facet_adaptive 未开).

### W07 merge_prune 的依赖 (保守正确)

merge_prune 触发条件: `t >= 3 AND len(best_node.slots) >= 5`.
- 依赖 expand 先把结构长到 ≥5 段 — 若 meta expand 不晋升, merge_prune 不触发
- 这是**保守正确设计**: 没有冗余段 (仍 4 段) 时 prune 无意义
- 若 E 成功长到 5+ 段 (iter1-2 meta expand CI>0), iter3+ merge_prune 会评估删段 → 淘汰无效模块

### E full run 能力级联

```
iter1: expand 攻 meta (路径1) + facet_edit 各轴
iter2: 若 iter1 meta 晋升 → 结构 5 段 + facet_adaptive 创建 meta 搜索轴 (路径2)
       若 iter1 meta 未晋升 → facet_adaptive 仍创建 meta 搜索轴 (独立)
iter3+: merge_prune 评估 (若 ≥5 段) + facet_adaptive 继续涌现
```

**E 相对 B 的核心优势**: B 用 1 条路径 (facet_edit) 在 4 段内搜索, iter2 饱和. E 用 3 条路径 (facet_edit + expand→meta + facet_adaptive→meta轴), 且后两条都针对 B 跳过的最大缺口 (meta 57%).
