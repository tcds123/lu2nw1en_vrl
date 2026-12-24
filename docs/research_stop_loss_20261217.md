# 研究方向止损清单（2026-12-17 维护轮）

> 站在独立研究者/项目负责人角度：哪些继续，哪些暂停，哪些已得出结论别再重复。**只写判断与依据，不重复实验细节**；依据指向已有文档。
> 分级：**KEEP**（继续）｜**REUSE**（作工具/资产/对照保留）｜**PAUSE**（暂停，等新证据）｜**RETIRE**（不再作为当前方向）｜**UNKNOWN**（证据不足）。
> 注意：**「没显著提升」≠「方法无效」**；负结果本身是资产（保留，别删）。

## 总表

| 方向 | 分级 | 一句话理由 | 重开条件（若 PAUSE/RETIRE） |
|---|---|---|---|
| 局部补丁 + 配对回归保护（当前主线，`skill_local_pilot`） | **KEEP** | round3 设计建议：先修正确性，再测一个假设 | — |
| APPS-Plus 统一契约的判题正确性（D5/v2/独立） | **KEEP** | 没有统一判题，后面一切比较都不稳 | — |
| Stage 5 知识积累（付费 A1 在跑） | **KEEP（在跑，不干预）** | 已有 4,156 调用预算/隔离验收；等它出结果 | — |
| Flash Thinking 研究（RQ1/RQ2 计算画像） | **KEEP** | 12-16/17 新增：deadline 弃题偏差、max_tokens 8000 单例 bug 已修；短轮可做 | — |
| LiveMath 主线（V3.2 test106 已有结论，cross-model 空白） | **PAUSE** | V3.2 内结论已饱和；GLM 只剩选择信号、Test 未验；用户 12-09 裁定我这轮不负责 LiveMath | 有新预算/新模型时做「GLM LiveMath 选择→独立测试」或「同 skill 跨模型平移」 |
| 复杂 facet 树 / 多算子（expand/overlay/crossover/strengthen） | **RETIRE** | Run E v3、Run F 全部 0 晋升；n=71/k=3 下 crossover 结构封死 | 无（除非换更大 n 且能证明信号>噪声） |
| 持久化树 / Global Inherit / Unified Select | **RETIRE（作性能贡献）** | V1-V7 工程 PASS，0 性能贡献（Run F 12/12 KEEP） | 无 |
| 门控阈值反复调参（A_resguard / τ / Wilson 上界扫描） | **PAUSE** | 已有多轮阈值扫描无独立收益证据（P2 机制桶在跑） | 机制桶出显著信号后再看 |
| 重复的合成模拟 / 门控 mock | **RETIRE（新做）** | `gate_mock.py` 已证逻辑；再跑同构模拟不增信息 | 换假设时compose新夹具 |
| 为微小差异做大量重复采样（k↑ / n↑ 想「证明等效」） | **PAUSE** | n=71/106 分辨率本就到顶；round3 说「删单题会并列」→ 小效应不可稳定 | 有独立开发池 + 预注册后 |
| LiveMath 特殊选项（meta）大规模搜索 | **RETIRE** | 增益集中在 meta（n46），非 meta 60 题 10 行 CI 全跨 0；这是数据集固定句式 | 除非做语义等价改写 + 含同类措辞错误选项的盲测（预注册） |
| 候选合并（crossover 风格 / 拼接两份技能） | **RETIRE** | round3 明确「不建议做合并实验，不为上界拼接规则」 | 无 |
| 第二轮「D5 多 case 生产缺陷」假设 | **RETIRE** | 已证伪：旧适配器混入先前 driver；正确适配器 128/137 消失 | 无 |
| 再审计已经审计过的历史（第 4 轮全面 Review） | **RETIRE** | round3 已封版；只对影响主结论的严重错误另立复核 | 出现新证据指向主结论 |
| 重建"历史 137 条 / 旧 D5 解释" | **RETIRE** | 已在 round3 撤回，别引用 | 无 |
| 多份功能相近的 baseline（再建第三套 S₀ / SkillOpt） | **RETIRE** | 已有 S₀ 与真 SkillOpt 两条基线 | 无 |
| SkillOpt 在 stdin=list 接口退化的机制假说 | **UNKNOWN** | 已观察到统计'differ'，因果归因未经夹具验证 | 脱敏夹具三入口验证后再写 |
| 双角色分工（推理 non-thinking + 编辑 thinking） | **UNKNOWN** | 无任何实验证据，只是待验证方向 | 先离线 feasibility |
| 跨模型机制平移 P3 | **PAUSE** | 已有 S₀/LEAF2 部分平移，未系统化 | 有预算时 |
| 防截断 skill 主动进化 | **RETIRE** | tool mismatch，已裁决（trunc_gate 只作 passive gate） | 无 |
| AIME 线 | **REUSE（excluded）** | 跨年旁注，非交付焦点（`EXCLUDED.json`） | — |
| GLM NB v2-full | **RETIRE** | iter1 后用户决定不重跑 | 无 |
| Pro evolver 续跑 | **RETIRE** | `p2_..._085901` 只有 S₀ 缓存，不续 | 无 |

## 已经得到答案却被反复重启的方向（重点）

1. **「SkillOpt 在 APPS-Plus 上是不是有害」**——答案是**依模型不同**：GLM 上大幅 +8.83；Pro 上 −1.82（显著）；Flash 描述性 −1.70。不是方法无效，是「模型×数据」条件依赖；且这些都是 D5 判题下的历史分数，别当公平比较引用（round3）。
2. **「facet_tree 多算子有没有用」**——不是「没测过」而是「测过、0 采纳」。唯一要注意的例外：**原版 Run E 的 +6.92 来自一次 expand 晋升**（`Meta-Option Literal-Text Matching`），所以不能写「expand 无用」。
3. **「Thinking 为什么不可用」**——已结束：字段写法 bug + 非流式（`docs/flash_thinking_rootcause_20261214.md`）；仍在未解的是「服务端 effort=5 是否生效」（部署侧）。
4. **「Routed 门控为什么看起来更好」**——已有代码级解释：S₀-pass 题复用 cache，回归结构性不可见（RQ3）。
5. **「LEAF2 是不是最好的 skill」**——不是，共享基线不可区分（`common_paired/SUMMARY.json`）。

## 一直在增加成本却没增加实验信息的方向（建议停）

- 继续给 facet 树加算子/加轴/加门控参数（0 采纳）；
- 用同一批已用于门控的 Val 反复重判（round3 指出「历史 Val 重判 ≠ 新 Test 成绩」）；
- 重新打包评审材料（已有 `for_review/` 与 `review_followup/` 两套，且 `review_followup` 双份目录，见资源报告）；
- 在 n=71/k=3 上做「删一题稳健性」这类分析（round3 已给结论：会并列）。

## 有正结果但不要过度外推的（REUSE 但要标边界）

- LiveMath V3.2 test106: Run B/E/G₃/LEAF 显著 > S₀（但 LEAF2 回顾择优；共享基线后不可区分；跨模型未验）。
- Flash Arm1 +2.68pp（D5 判题、历史；仅 iter1 晋升；无响应可重判）。
- Pro Evolver vs SkillOpt +2.79（但 Evolver 相对 S₀ 不显著；技能绑定刚刚更正）。
- GLM SkillOpt +8.83（但该臂用 native 接口、fn-call 暴露；「SkillOpt 强」需在所有新实验用统一契约复核）。
