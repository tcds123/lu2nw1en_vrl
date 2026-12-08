# LiveMath B7–B11 独立验收测试包

基线提交 **afb16d83bd54745f772e4403147b937ce6d670dc**。本目录可放在工作树内或其他位置。用 --repo 指向 Claude Code 的隔离工作树。脚本只写临时目录和显式指定的 JSON，原始审计报告保持原样。

## 运行

需要 Python 3.10+、Git、NumPy 和工作树内已有的 vendored SkillOpt prompt 与评分器。本轮使用 Python 3.12.16、NumPy 2.3.5。无需 pytest、模型凭证或网络。

```sh
cd /path/to/livemath_b11_acceptance
python run_acceptance.py --repo /path/to/afb16d8-worktree --mode baseline \
  --json baseline-rerun.json
python run_acceptance.py --repo /path/to/fix-worktree --mode repair \
  --json repair-results.json
```

- **baseline** 验证 HEAD 精确等于指定基线。已知错误按预期复现时打印 REPRODUCED，健康对照打印 PASS。全部匹配则退出 0。
- **repair** 使用同一组入口和 fixtures，检查修复目标。任何行为仍不符、用例未到达或执行异常均退出 1。
- **--case** 可重复传入以选用例。例如仅验 E Prune 和报告参考。

```sh
python run_acceptance.py --repo /path/to/fix-worktree --mode repair \
  --case e-prune-current-g --case commit-reference-mismatch
```

## 文件和测试边界

| 文件 | 内容 |
|---|---|
| run_acceptance.py | 用例、逐题得分、基线预期、修复断言和 CLI。 |
| fixture.py | 计划题集、固定模型返回、传输异常注入、状态读取及只读观察。 |
| baseline-afb16d8.json | 实跑记录，包含基线和修复预期、实际参照、评分、候选、采样次数和落盘状态摘要。 |
| baseline-afb16d8.log | 基线运行简表。 |

经典版与 E 版分别执行实际 skill_evolver_math._run_facet_tree、skill_evolver_math_e._run_facet_tree。终局用例分别执行 eval_L2_L3_test.main 和 eval_skillopt_baseline.main，从临时 test/items.json 加载固定题集。Reference 错配一例调用真实 _op_commit，Donor 用例调用普通和定向 selector，以及历史父本采样。

仅在 chat_target 注入固定的生成返回和逐次 rollout 响应。真实 gen_facet_candidates、结构 guard、诊断、模块组装、采样循环 run_one、答案评分、eval_paired、eval_on、bootstrap、Archive 准入、选优和提交均参与执行。sys.setprofile 只记录真实入参和返回。导入适配提供离线 transport、温度配置和未使用的外部依赖入口，模型提示和答案判定继续使用 vendored 的源码。Python audit hook 拦截网络连接和 DNS，未计划的模型调用会直接报错。

## 固定输入

- 搜索集 100 题，qid 为 q0–q99。诊断默认空。E Prune 有四道诊断题 q90–q93，用 if and only if 文本触发真实故障分类与扩段。
- 每份 Skill 由各段的 audit 标记决定固定身份。分数参数 N 表示 q0–q(N−1) 返回正确标签 A，其余返回 B。传输失败由预定的 Skill、阶段、qid 和采样序号触发。
- 普通搜索 k=1，覆盖/有效 k 异常及 L2 用 k=3。两个 L2 入口使用 106 题，固定选项顺序。生产代码设置温度并执行原始题级 bootstrap。搜索 seed=7，父本资格采样用 128 个确定的轮次。
- Crossover MP 的拦截例仅对旧 S₀ 初评提供 50% 的独立样本。正式 paired 的候选结果为 74%，当前 G 为 64%。另有正向对照实际完成这项 paired 比较并晋升。
- E Prune 通过真实 Expand 添加 Iff 模块。第三轮模型只输出单轴修改，随后真实继承、叶比较和 Prune 负责组装、评估和提交。

## 基线实际行为与修复要求

| 场景 | afb16d8 实际观察 | 修复验收要求 |
|---|---|---|
| E paired 50→60→64 | 第二步测了 64 vs 60，最终停在 60。 | 64 成为 G，两次合法晋升。 |
| E 异分支挑战全局 | L=55、G=60、C=64。只测 C vs L 并更新叶，全局仍为 60。 | 两路独立取证，合法全局晋升到 64。 |
| Inherit 下 L/G 两路 | E 只测 C vs G。候选 64 优于叶 50、低于 G=68 时，叶和 G 均不更新。 | 单独比较 L 与 G，只更新叶并保留 G=68。 |
| 两版双候选正反序 | E 正序提交两次，逆序一次。经典版两种顺序各一次。 | 54 和 56 均确实评估，两种顺序都仅提交一次 56。 |
| 两版 non-paired warm start | S₀=50，起点 L=G=68，C=64。两版均提交 64。 | 叶与全局保留 68，零晋升。 |
| 两版分目标 no-op | C=L 或 C=G 时另一路同被跳过。 | C=L 仍对 G 评估，C=G 仍可更新弱叶，跳过自比较。 |
| E 陈旧 G Prune | 第三轮五段 G=68，删段 C=64，实际用轮初 60 的证据提交 64。 | 对当前 68 建立证据，保留五段 Skill，Prune 零晋升。 |
| 错误 reference | 用真实提交谓词检查 COMPLETE 正增益报告，错误参照也被接受。 | 错配拒绝，同样的正确参照报告通过。 |
| L1 一半题或不足 k | 两版均可在 50/100 或一侧每题仅 2/3 条有效返回时晋升。 | 两种均不得晋升。 |
| 不完整候选成为赢家 | 全覆盖 +40 pp，与只有 50/100 有效题对的 +60 pp 候选竞争，后者获胜。 | 只提交完整的 +40 pp。 |
| Crossover MP 初筛 | 旧 S₀ 初评无增益时，正式 C vs G 从未发起。 | 完成 C vs G，74 合法替换 64。 |
| Archive 准入 | 真实 Pool Filter 给 +4 pp 和 +10 pp 两者传入了同一个 +10 pp。 | 每名候选都使用自己的证据。 |
| 普通/定向 donor 与历史父本 | 只交换两异参考节点的旧 CI 就使两种 donor 排名翻转。原有历史文本被排除出父本池。 | 跨参考排序不受旧 CI 干扰，原有合格文本仍有取作父本的机会。 |
| 两个 L2 入口 | 1/106 为 incomplete；53/106 和题号齐全但有效 k 不足时均 strong；完整正向对照 strong。 | 缺题和有效 k 不足均 incomplete，完整对照仍 strong。 |

**未冒充运行结果的范围。** E main 的预算中止、真恢复、完整报告身份及持久化、能力矩阵事件归因均未在本包新增真实入口用例。Prune 是真实搜索入口，warm start 直接给 tree 输入冻结 S₀ 缓存和不同启动 Skill，未验证 CLI 恢复读盘。L2/L3 脚本实际运行，当前断言用于正式 L2 判据。

若修复改名 _op_commit、改变报告 schema 或更换生成接口，在 fixture 层重接到新的真实入口，保持语义及负例断言。若重命名但仍保留 MP 的旧初评，需调整阶段匹配。本包不更改竞争、统计或提交逻辑。
