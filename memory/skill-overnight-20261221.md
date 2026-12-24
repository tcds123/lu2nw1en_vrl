# 2026-12-21 · 历史技能机制夜间实验

- 阶段 1：24 个已冻结 stdin Train；GLM-5.2 / DeepSeek-V4-Pro × 空、1797 字符初始、GLM Step15 × 原生/显式契约外壳 × 2 次请求。按身份复用 288 个新外壳回执；旧外壳新请求 288 槽。两模型均 temperature=0/cap=16384/stream/显式 thinking off；并发 8，历史输出只读。旧外壳从原生源码重建，改变的是 system+user 整体，不是复原历史正式 API 参数。样本为已接触 Train；外壳新旧存在运行时间混杂。
- 全 640 已核对逐请求身份：`outputs/skill_overnight_20261221/archive_verdicts_v2.json`，分层/转移/跨模型交互汇总 `archive_summary_v2.json`。GLM Step15 对空 +3.75 pp [−3.75,+12.50]，对初始 +10.00 pp [0,+21.25]，初始回退 8/9 槽恢复、两次同向仅 1 题。Pro Step15 对初始 −5.00 pp [−12.50,+2.50]；跨模型差 −15.00 [−28.75,−1.25] 为探索性，不能归因给某条规则。历史 640 回执 0 infra、9 length、2,033,655 tokens；见 [夜间报告](../OVERNIGHT_RESEARCH_REPORT.md)。
- 两次历史训练各覆盖当前 785/785 Train 实际 rollout ID；互斥开发题不作历史 held-out。近期候选设计/筛选接触排除后 307 可选，参考复核独立函数仅 2，调整每批 50 stdin / 13 类方法 / 1 独立函数。函数题使用契约兼容旧风格改写，不能宣称历史请求原样等价。Val64/Test 未打开。整段切词候选设计已实现删除、mute、单独加入、等长 placebo；只能测边际变化，不能证明介导。
- 最初由助手启动时被 Auto mode `[Data Exfiltration]` 拦下；六项零 API 单测通过。用户直接执行后 `bbra4r2q0` 于 2026-12-22 13:48 (UTC+8) 正常完成阶段 1–3，288+1,536+1,280=3,104 新回执；0 缺测/infra/重试，29 `length`，9,462,000 tokens，约 4h40m。
- 64 Train：GLM Step15−空新 +13.28 pp [5.47,21.88]，两批 +10/+7；旧 +7.03 [0,14.84]；Pro 新 −0.78、旧 +0.78，均跨零。新外壳 Pro−GLM 差 −14.06 [−24.22,−3.91]。外壳交互跨零；GLM 初始负迁移未稳定复现。
- 切词单独加入 vs 字符等长 placebo 两模型均 0.00 pp，Pro AST 命中 97/98 vs 77/100，程序行为与准确率分离。删除 Step15：Pro +3.12 [−2.34,8.59]，GLM −4.69 [−11.72,1.56]；不晋升。`selection.json=insufficient_discriminating_evidence`，阶段 4 未触发，独立 Train 64 未送评、Val64/Test 未访问。下一步统一契约下原生 SkillOpt 等预算 adapter 预检，未跑。完整表/逐题/复现见 [最终报告](../OVERNIGHT_RESEARCH_REPORT.md)。
