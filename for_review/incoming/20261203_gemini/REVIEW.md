# Skill Self-Evolution 实验交付包（2026-12-02 版）独立外部审查报告

- **审查方**：Gemini 独立审查
- **审查日期**：2026-12-03
- **审查基准**：交付包根目录（`README.md`、`code/`、`outputs/`、`memory/`、`docs/`、`data/`）原始文件与零 API 确定性复算（脚本 `incoming/20261203_gemini/verify_audit.py`，复算结果 `incoming/20261203_gemini/audit_verification.json`）。
- **已知问题去重原则**：已在 `docs/phase2_issues_202611.md`（至 #154）与 `docs/phase2_issues.md`（至 2026-12-01 B7–B11 暂停记录）登记的基础设施/进程组/超时类问题不再重复登记；仅当 `README.md` 的核心叙事、数字或“已修复”声明与盘上真实代码/产物直接冲突时，予以点名更正并评估其对论文结论的影响。
- **证据等级定义**：
  - **【事实】**：由本交付包内源码、JSON 产物、原始数据集经确定性计算直接核实的结论。
  - **【推断】**：由多项【事实】按统计/算法逻辑严密导出的判断，结论成立依赖显式声明的前提。
  - **【假说】**：与现有观测相容、但尚需新增对照或采样实验才能与其他竞争机制区分的因果解释。

---

## 0. 总体裁决（Executive Verdict）

**核心裁决：必须改变论文结论与核心叙事框架，但现有证据既不支持宣告“Skill 自进化范式在强模型/数学上死刑”，也不支持“仅仅修了几个工程 bug 后必然转正”。**

`README.md` 将当前战局概括为“Flash (+2.68pp) 与 AIME (+0.100) 成功、Pro (−0.71pp) 与 LiveMath (0 晋升) 失败”的二元对立，这一概括在**事实层与机制层均存在关键偏差**：

1. **审点 1（Pro −0.71pp）不是“19pp 分布偏移导致的经典 val 过拟合”**：`tf_run_log.json` 中的 `baseline_val.pass = 0.6083` 与 `iter1 val_new_delta = +0.930` 被我们从原始缓存精确还原到小数点后 16 位——它们是由 **4 道 `agent_ok=False` 的 `-3.0` 哨兵值混入均值（直接拉低 12.00pp）**、**D5 空响应重评把 21 道 fn-call 题（含 12 道 S₀ 已通过题）抹成 `-3.0`（使内存基线均值跌至 `-0.1417`，产生 `0.7883 - (-0.1417) = +0.9300` 的虚高 delta）**，以及 **`eval_on_routed` 只在 S₀ 失败题上测候选、结构性隐去 S₀ 通过题上 8.66% 的回归代价** 三者叠加造成的门控目标错配。剔除这三项失真后，`val` 本身的无路由预期净收益就在 `−1pp` 附近，与 `test` 的 `−0.71pp` 完全一致。
2. **审点 2（LiveMath）不是“全线 0 晋升不 work”，而是“总体显著增益几乎 100% 来自确定性文本捷径”**：交付包内 Run B（`+6.60pp`, 95% CI `[+1.26, +12.58]pp`）与 Run E（`+6.92pp`, 95% CI `[+0.94, +12.58]pp`）在独立 `test=106` 上实测总体显著为正（README 仅摘取了 `n_parallel=1` 的 Run C 报“0 晋升”）。但分层复算表明：全部 5 个非空实验臂（Run A/B/D/E + SkillOpt）在 **46 道含固定 meta 文本题（出现即 100% 为正确选项）** 上均大涨 `+10.14pp ~ +18.12pp`，而在 **60 道纯定理推理题（`not_meta`）** 上为 `−6.67pp ~ +1.67pp`（4 负 1 微正，CI 全部深跨零）。
3. **审点 3（设计 vs 实现）首先存在“张冠李戴”风险，其次数学线源码的竞争语义尚未闭环**：Pro 实际运行的是 `tf_skill_optimizer_appsplus.py`（经验蒸馏→合并→全局重写，**未收入 `code/`**），而非 `code/skill_evolver_math*.py` 的 `_run_facet_tree`；把数学线的 `Prune` 或双路竞争缺失归因为 Pro `−0.71pp` 的根因不成立。同时，数学线 `code/skill_evolver_math.py` 声称“已实现 C vs L + C vs G 双路评估、B7/B8/B9 已修、已含 F0”与源码实况不符，且简化修改在非配对路径引入了“劣于当前全局最佳 `G` 的候选直接覆盖 `G`”的新回归缺陷。

---

## 1. 前置审计：交付包口径核正与双代码库解耦

### G0：严格解耦 APPS-Plus 与数学线两套异构实现，更正 README 八处基础事实偏差
- **证据等级**：【事实】+【推断】
- **审点归属**：交叉（1 / 2 / 3）

**核查依据**：
1. **双代码库异构（阻断跨线机制归因）**：`outputs/rq3_pro_arm1_analysis/arm1_training_script.py:145,166` 与 `tf_run_log.json:48-62` 证明 APPS-Plus（Flash / Pro Arm1）执行的是 `/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py`（参数 `--iters 3 --g 4 --train_n 21 --num_exp 3 --max_pool 12 --ablation_arm full`），**该核心源码未包含在 `for_review/code/` 中**；而 `for_review/code/skill_evolver_math.py` 与 `code/skill_evolver_math_e.py` 是数学线 Facet-Tree 进化器。README 第 52 行将 Pro 标为 `Evolver Arm1 (facet_tree)`、第 153 行称“Pro 实验使用的是非 E 版 `skill_evolver_math.py` 故缺 Prune”，均与事实不符。
2. **README 关键数字与包内产物核对表**：

| README 表述位置 | README 记载 | 包内实测事实 | 核验来源 |
|---|---|---|---|
| 审点 1 表（L13） | `DeepSeek-V4-Pro (thinking mode)` | 训练脚本硬编码 `QWEN_CHAT_ENABLE_THINKING="false"`，而 `test_s0_summary.json` / `arm1_test_summary.json` 记 `"thinking": "server_default"`（服务端默认开思考，客户端环境变量配置前后不一） | `arm1_training_script.py:65`, `arm1_test_summary.json:38` |
| 审点 1 表（L15–16） | `S₀ hard_rate 0.7982 (2141/2689)`；`Arm1 0.7911 (2131/2707)` | 混拼了跨快照分子分母：`2141/2689 = 0.7962`（早期 S₀ 快照，缺 76 题），`2131/2707 = 0.7872`；`0.7982 = 2136/2676` 与 `0.7911 = 2117/2676` 是最终配对交集（S₀ 有效 2694、缺 71）上的通过率 | `rq3c_paired_report.json:9-33`, `test_s0_summary.json:85-88` |
| 审点 1 表（L16） | `Arm1 (3 轮进化, 3494 chars)` | 受测 Arm1 冻结 skill（`sha256=5be5cdf5…`）实为 **3361 chars**（即 iter1 被接受版本，iter2/3 被拒回滚）；包内未附 Arm1 最终 skill `.md` 原文 | `arm1_test_summary.json:30-31`, `tf_run_log.json:14` |
| 审点 2 表（L74, L81） | `Run B (n=20, 799 道)`；`LiveMath MCQ 是选项多选` | 原始题库共 **177 道五选一单选定理题**（1 个 `correct_choice` + 4 个 `choices`，`livemath_s0.md:16` 要求输出单一选项字母）；历史划分为 `select=71`、`test=106` | `data/livemath_raw/*.json`, `livemath_s0.md:16` |
| 审点 2 目录（L200, L255） | `run_e/ — Run E (E-修正, 1 轮 L2_L3)` | `run_e/evolver_log.json` 时间戳为 `20261129_131241`（早于 12-01 E-corrected 缺陷审计），含 3 次中断恢复（轮次序列 `[1, 1, 1(403空转), 2(403空转), 1]`），且 `resume3` 命令行 `--init_skill` 误传了 7 月旧文件（靠 `--resume` 覆盖 `best_skill`） | `outputs/fullrun_livemath/run_e/evolver_log.json:2,566,598` |
| 包内 LiveMath 划分 | 历史实验用 `1-3-6`（`train18/val53/test106`） | `data/livemath_seed42/` 打包的是 `2:1:7` 划分（`train35/val18/test124`）；经集合交集核验，全部 L2/L3 产物的 `test106` 与包内 `train35 ∪ val18` **零重叠**，且 `select71 ∪ test106 = 177` 严格闭合（属打包错配，非数据泄漏） | `data/livemath_seed42/*/items.json`, `run_c/s0_cache.json` |
| 审点 3（L153, L212） | `skill_evolver_math_e.py 不在 for_review/code/` | 实际**已在** `for_review/code/skill_evolver_math_e.py`（5095 行） | `code/skill_evolver_math_e.py` |
| 审点 3（L208, L231） | `skill_evolver_math.py (含 F0)` | `skill_evolver_math.py` 中**完全不存在** `candidate_validity_gate`（0 处匹配）；F0 仅在 `skill_evolver_math_e.py:408` 定义 | `code/skill_evolver_math.py`, `code/skill_evolver_math_e.py:408` |

- **最小验证实验**：已通过 `python3 incoming/20261203_gemini/verify_audit.py` 完成全量零 API 核验。在论文定稿前，须补齐 `tf_skill_optimizer_appsplus.py`、Pro `test_s0_cache.json`、Pro 受测 `frozen_skill.md`（3361 chars）及每个发表 run 的精确源码 SHA256 清单。

---

## 2. 审点 1 深度审查：DeepSeek-V4-Pro 为什么低于 S₀ 基线？

### G1：Pro 的 `−0.71pp` 属于“单配置下未检出正向收益（双向大幅抵消）”，既非“强模型无效定论”，也无“修复必正”保证；缺失敏感性收紧界需更正
- **证据等级**：【事实】+【推断】
- **审点归属**：1

**统计复算与核查**：
1. 在 `n = 2676` 共同有效配对集上：双过 `1951`、双错 `374`、救回 `166`（占 S₀ 失败 540 题的 `30.74%`）、回归 `185`（占 S₀ 通过 2136 题的 `8.66%`）。净增益 `−19/2676 = −0.7100pp`，McNemar 双侧精确 $p = 0.3367$，条件精确 95% 区间 `[−2.11, +0.70]pp`。
2. **候选并非“在强模型上不起作用”，而是“高救回伴随同量级回归”**：`351` 道不一致题证明 3361 字的进化 skill 强烈改变了 Pro 的解题行为；D1′ 对 185 道历史回归题重生成（165 道非 infra）仍观察到回归复现 `49` > 翻转 `20`（McNemar $p = 0.000636$），说明在特定难题上 Arm1 确实存在非纯随机的系统性负迁移，同时单次 temp=0 采样下也有高达 `70.3%` 的状态翻转/未复现率。
3. **缺失敏感性边界（`rq3c_missing_sensitivity.json`）存在两处数学与表述错误**：
   - 89 道未配对题拆分为三层：仅 Arm1 缺 `18` 题（已知 S₀ 为 `7` 过、`11` 错，净增量范围 `[−7, +11]`）、仅 S₀ 缺 `31` 题（由 `arm1_test_combined.json` 核实 Arm1 为 `14` 过、`17` 错，净增量范围 `[−17, +14]`）、两臂皆缺 `40` 题（范围 `[−40, +40]`）。
   - 因此全量 `2765` 题上尊重已知单侧观测的 **Manski 精确识别界（Sharp Identification Bounds）为 `[−83, +46] / 2765 = [−3.00pp, +1.66pp]`**。
   - 原报告 `tightened_known_side_bounds = [−0.94pp, −0.43pp]` 在算“上界”时既把 18 道仅 Arm1 缺失题强行假定为 Arm1 全败，又把 40 道双缺题净效应强行置 0，**数学上不是合法上界**，不能据此宣称“无论缺失怎么补都是负向”；而 README 第 23 行写 `最坏 −3.91 pp / 最好 +2.53 pp (基本 CI 都跨 0)` 同样失实——原 JSON 第 378、400 行明确显示该两端点条件 CI 分别为 `[+1.01, +4.01]pp`（$p=9.8\times 10^{-4}$）与 `[−5.35, −2.41]pp`（$p=3.0\times 10^{-7}$），**均不跨 0**。

- **改变论文结论**：删除“Pro 倒赔证明强模型天花板效应”或“缺失怎么补 CI 都跨 0”的表述。**替代叙事**：*“在 APPS-Plus 2676 道共同有效测试题上，当前单样本无保留门控版进化器在 DeepSeek-V4-Pro 上取得 166 道救回与 185 道回归（净 −0.71pp，McNemar p=0.34，全集非随机缺失识别界 [−3.00, +1.66]pp），表明全局增补型提示词在强基线（79.82%）模型上仍具显著局部纠错能力（救回率 30.7%），但在缺乏 S₀ 成功保持约束时会引发等量级的难题回归抵消，尚未证实净正向收益。”*
- **最小验证实验**：零 API 层面已完成四格表与 Manski 上下界闭合复算（见 `audit_verification.json`）。后续若提交改进版算法，须在**未参与 185 题失效诊断的新独立切分（或竞赛级保留集）**上做预注册配对评测，不得在已污染的 2676 题上调参刷正。

---

### G2：所谓“19pp val/test gap 与 iter1 +18pp 经典过拟合”是测量假象；真正的致命瓶颈是门控目标函数与测试目标函数不一致
- **证据等级**：【事实】+【推断】
- **审点归属**：1

**精确代数还原（直接回答 README 第 35–37、62 行疑问）**：
我们对 `val_s0_cache.json`、`data/appsplus_seed42/val/items.json` 与 `tf_run_log.json` 做了逐位对齐，**将 `0.6083` 与 `+0.930` 精确还原至小数点后 16 位**：

1. **为什么 `baseline_val.pass = 0.6083333333333333`？**
   - `val_s0_cache.json`（恰为 `val[:100]` 前缀）中，96 道 `agent_ok=True` 有效题的 `hard` 通过率为 **`68/96 = 70.83%`**，连续 `pass_rate`（soft）之和为 `72.83333333333333`（有效均值 **`75.87%`**）。
   - 另有 **4 道 API 基础设施失败题**（`4199, 4232, 5445, 7067`，`agent_ok=False`），其 `pass_rate` 被写入哨兵值 **`-3.0`**（4 题合计 **`-12.0`**）。
   - 代码未过滤 `agent_ok=False` 即直接对 100 题求均值：
     $$\text{baseline\_val.pass} = \frac{72.83333333333333 + 4 \times (-3.0)}{100} = 0.6083333333333333$$
   - **结论 1**：README 拿混入 `-3.0` 哨兵值的 soft 均值 `0.6083` 去对比剔除 infra 后的 test hard 均值 `0.7982`，虚构出了“19pp 分布鸿沟”的主体（其中 **10.00pp~15.04pp 纯属 `-3.0` 错误码算术污染 + soft/hard 指标混用**）。
2. **剔除哨兵值后，为什么 `val100` 有效 hard 通过率（`70.83%`）仍比 `test`（`79.82%`）低 `8.99pp`？**
   - 核查 `data/appsplus_seed42/{train,val,test}/items.json` 发现：三段均 100% 为 `interview` 难度、题长相近（均值 `1682 / 1663 / 1714` 字符），全量 `val395`（Flash 实测有效率 `70.81%` vs `test` `72.44%`）并无系统性分布偏误。
   - 偏差源于只截前 100 题 `val[:100]`：该前缀恰好抽中 **21.00%（21/100）的 fn-call 题**，是 `test` 集 fn-call 占比 **10.52%（291/2765）** 的整整两倍！而 `appsplus_s0.md` 标题即限定 `stdin/stdout`，完全未提 `class Solution`，导致 Pro S₀ 在 `val100` 的 fn-call 题上仅 `12/21 = 57.14%`，而在 stdin 题上达 `56/75 = 74.67%`（与 `test` 的差距在 `n=96, SE=4.1pp` 有限样本二项波动范围内）。
3. **为什么 iter1 出现 `val_new_pass = 0.7883`、`val_new_delta = +0.930` 却在 test 上 `−0.71pp`？**
   - **第一层失真（D5 空响应重评抹零）**：因 `val_s0_cache.json` 未存 `response`，内存中的 `rebuild_fn_call_cache` 对全部 21 道 fn-call 题（含 12 道原 S₀ 通过题）用空串重评打出 `EmptyCode`（`pass_rate = -3.0`），使内存 D5 基线均值暴跌至：
     $$\frac{60.833333 - 12.0 + 21 \times (-3.0)}{100} = -0.141667 \implies \text{val\_new\_delta} = 0.788333 - (-0.141667) = +0.930000$$
   - **第二层失真（真正的机制病根——`eval_on_routed` 单向零退化门控）**：`eval_on_routed` 保留了 56 道 S₀ 已通过的 stdin 题不测候选（默认回归 = 0），仅在剩余 44 题上跑候选拿到总分 `78.8333/100`。若与真实有效 S₀ 基线（96 题 `72.8333` + 4 道 S₀ 未测题正常水平 `~2.8` ≈ `75.7/100`）相比，iter1 的单向救回增量仅约 `+3.1pp`；一旦计入未测的 56 道 S₀-pass 题按 `8.66%` 退化率产生的约 **`−4.8pp` 回归代价**，**即使在 `val100` 本身上，无路由净收益预期也是约 `−1.7pp`**！
   - **结论 2**：门控对强模型并非“因 val/test 异分布而不可信”，而是**因为当前 L1 门控优化的是 Oracle 路由上界 $\mathbb{E}[\max(S_0, S_{\text{new}})]$（只奖救回、零罚回归），而测试集考核的是独立部署净收益 $\mathbb{E}[S_{\text{new}} - S_0]$**。在基线高达 `80%` 的强模型上，可退化基数（`80%`）是可救回基数（`20%`）的 4 倍，不测 S₀-pass 保持率的门控在数学上必然选出“激进救回但净收益为负”的候选。

- **最小验证实验**：取全量清洗后的 `val395`（剔除坏题 3011 及 `agent_ok=False`），对历史 iter1/iter2/iter3 三个候选 skill 与 `S₀` 做**全题非路由配对评测**（同时测 S₀-pass 与 S₀-fail），验证全题配对 `val Δ` 是否与 `test Δ`（`−0.71pp`）同向且消除 `+18pp` 假象（约 `394 × 3 = 1182` 次调用）。

---

### G3：21 题训练池受限于“有效监督稀疏 + 评测契约混淆 + 池合并有损压缩”，靠同题重采样无法弥补，且 D4 预注册 M1/M3 存在统计偏差
- **证据等级**：【事实】+【推断】（经验相互干扰属【假说】）
- **审点归属**：1 / 交叉

**核查依据**：
1. **真实可用失败信号远少于 21 题**：`train_s0_cache.json`（只取了 `train790` 的前 80 题！）中 `hard==0` 共 21 题，含 **4 道 `-3.0` infra 失败**（直接导致 `tf_run_log.json` 中出现超物理上限的 `train_mean_best_delta = 1.1905 ≈ 25/21`）。剩余 17 道 `agent_ok=True` 失败中，按最新 `d2p_redo_20261202.json` 与 Issue #153/#154，仅 **3 道 fn-call 题（`3516, 5449, 5987`）** 通过契约 oracle 全判，13 道 stdin 题受制于路由/浮点尾零/空白符契约未闭合，1 道（`1430`）参考解缺 `import collections`。
2. **回答 README 第 63 行（21 题是否致命 vs pool/重采样能否弥补）**：
   - **并非方法论上的死刑**（因为 `data/appsplus_seed42/train/items.json` 本身就有 **790 道题**，是历史脚本硬截前 80 题人为制造了小池；扩至 `Train790` 后 Pro 预计有 ~150+ 道真实失败，足以覆盖常见错误簇）。
   - **但“同题重采样”与“调 pool”各自只能解决一半问题**：同题多次采样只能滤除“偶发手滑型假失败”，**不能增加错误类型的覆盖度**；而在扩池至 `Train790` 后，`tf_skill_optimizer_appsplus.py` 的 `--train_n 80` 截断与 `merge_experiences` 硬上限 **`max_pool=12`**（将百余条单题经验 20:1 强压成 12 条再一次性重写 ~3400 字全局提示词）会抹平细粒度接口条件（如 `class Solution` vs `stdin` 分支），造成跨题型规则串扰。
3. **对 `docs/d4_gate_evidence_preregistration.md` 的提前预警**：
   - **M1（仅在初次 `|Δ_i|≠0` 题上重采候选 R=3 取多数票，S₀ 单样本固定不重采）有选择性偏差与口径偏移**：(a) S₀ 保持单样本而候选改多数票，比较的是 `pass@majority(3)` vs `pass@1`（偏向候选）；(b) 只在初次发生变化的题上重采，漏掉了初次同分但真实有差异的题。
   - **M3 算术笔误与结构局限**：`val395` 中 `n_s0_pass ≈ 279`，`ρ = 3%` 对应上限为 **`8` 题**（文档第 41 行误写为 `12 题`）；且 M3 仅设回归硬上限，仍未改为直接最大化全量验证集上的配对净收益 $\sum_i (c_i - s_{0,i})$。

- **最小验证实验**：(1) 先用修复 Issue #153 后的 v2 评测器在 0 API 下跑通 `Train790` 与 `Val395` 契约夹具；(2) 控制相同 API 预算做 `2×2` 离线/在线对照：`{Train80 vs Train790（无 infra）}` × `{max_pool=12 扁平合并 vs 按 stdin/fncall 分区池}`，确认增益来自失败池覆盖扩容还是分区防串扰。

---

### G4：Flash vs Pro 对照表遗漏同规模 SkillOpt 负结果，且 Flash `+2.68pp` 存在血缘断层与旧评测器未闭环限制
- **证据等级**：【事实】+【推断】
- **审点归属**：1 / 交叉

**核查依据**：
1. **同规模 2765 题上 SkillOpt 实为显著负收益**：README 第 50 行仅列 Flash SkillOpt 在 `n=300` 上的 `+1.0pp`（$p=0.72$），但包内 `outputs/appsplus_static_s0_2765/run_summary.json` 与 `flash_audit.json:537-546` 已记录同一 SkillOpt 最优 skill 在全量 **2765 题**上的表现：`1956/2765 = 70.74%` vs S₀ `2003/2765 = 72.44%`，**净退步 `−47` 题（`−1.70pp`，双侧 McNemar $p \approx 0.019$）**；Flash Arm1（`2077/2765 = 75.12%`）相对 S₀ 净赢 `+74` 题（`+2.68pp`, $p = 8.02\times 10^{-4}$），相对 SkillOpt 净赢 `+121` 题（`+4.38pp`, $p = 3.33\times 10^{-8}$）。值得注意的是，SkillOpt 在 `summary.json:80,104` 中同样是在 100 道选择集上从 `0.58` 选出 `0.64` 后在 2765 题上倒赔 `−1.70pp`——这进一步印证了 **“100 题小选择集 + 激进重写”跨方法普遍容易引发全量回归**。
2. **Flash Arm1 的两处证据链缺口**：
   - 包内 `outputs/appsplus_evolver_flash/tf_run_log.json` 为 `20261113_101637` 运行日志，而 `flash_audit.json:380` 审计的 `+2.68pp` 来自另一运行 `tf48-arm1-full-20261117/run_20261118_091052`（包内缺 11-18 训练日志与最终 skill 文本）。
   - `flash_audit.json:386` 明确记载历史响应未落盘（仅存 `response_chars`），且 Issue #153（2026-12-02）指出 v1 fn-call 评测器存在 `print` 混入 JSON stdout 等假失败缺陷，历史 `+2.68pp` 无法在 0 API 下用 v2 评测器重判原始生成代码。

- **改变论文结论**：不可用“Flash SkillOpt (n=300) +1pp vs Flash Evolver (n=2765) +2.68pp vs Pro Evolver −0.71pp”做不等样本跨模型归因。**替代叙事**：*“在统一 2765 题历史评测口径下，Flash 上经验驱动进化（+2.68pp）显著优于 S₀ 及同规模 SkillOpt（−1.70pp），但该正向观测尚待保存完整响应的 v2 评测器复核；且 Flash 与 Pro 之间的差异同时混杂了基线高度（72.4% vs 79.8%）、训练合法失败池规模及门控缓存污染程度，不能单归因于模型强弱。”*
- **最小验证实验**：在 v2 评测器冻结且强制持久化原始 `response` 后，以完全相同的清洗训练池协议与全题配对验证门在 Flash 与 Pro 上各跑 1 次确认性对照。

---

## 3. 审点 2 深度审查：LiveMath 为什么未突破 & 该如何处置？

### G5：LiveMath 并非“全线 0 晋升”，但 Run A/B/D/E 与 SkillOpt 的全部正向收益均锁死在 `meta` 捷径子集，真数学推理子集全线零增益
- **证据等级**：【事实】+【推断】
- **审点归属**：2

**全量复算证据（`test = 106` 题，`eval_k = 3`，题级 1000 次 Bootstrap 95% CI）**：
我们复算了 `outputs/fullrun_livemath/` 下全部 5 份独立测试产物（连同 0 晋升的 Run C 共 6 臂），结果如下：

| 实验臂 | 配置要点 | 晋升数 | 隐含 S₀ (%) | 总体 Δ (pp) 与 95% CI | `meta` 46 题 Δ (pp) 与 95% CI | `not_meta` 60 题 Δ (pp) 与 95% CI | `meta` 对总体 Δ 贡献 |
|---|---|---:|---:|---|---|---|---|
| **Run A** | `n_par=1`, 叶隔离, 跳 meta | 2 | 36.79 | `+3.77` `[−1.57, +8.49]` | **`+10.14`** `[+3.62, +17.39]` | `−1.11` `[−8.33, +6.11]` | `+4.40pp` (非 meta `−0.63pp`) |
| **Run B** | `n_par=4`, 叶隔离, 跳 meta | 3 | 33.65 | **`+6.60`** **`[+1.26, +12.58]`** | **`+13.04`** `[+7.25, +20.29]` | `+1.67` `[−6.67, +10.00]` | `+5.66pp` (占总增益 **85.7%**) |
| **Run C** | `n_par=1`, `global_inherit` | 0 | (select 20.19) | `0.00`（`best == S₀`） | `0.00` | `0.00` | — |
| **Run D** | `n_par=4`, `global_inherit` | 1 | 35.22 | `+2.52` `[−2.20, +7.86]` | **`+10.87`** `[+3.62, +18.84]` | `−3.89` `[−10.56, +2.78]` | `+4.72pp` (非 meta `−2.20pp`) |
| **Run E** | `n_par=4`, 解禁 meta-expand + 动态轴 | 1 (expand) | 34.59 | **`+6.92`** **`[+0.94, +12.58]`** | **`+18.12`** `[+10.87, +26.09]` | `−1.67` `[−8.89, +5.56]` | `+7.86pp` (非 meta `−0.94pp`) |
| **SkillOpt** | LLM 文本优化基线 (`v0002`) | — | 35.85 | `+1.26` `[−4.40, +6.92]` | **`+11.59`** `[+4.35, +19.57]` | `−6.67` `[−15.00, +1.67]` | `+5.03pp` (非 meta `−3.77pp`) |

**关键机制发现**：
1. **Run C 的 0 晋升不是因为跨轴继承有害，而是因为 `n_parallel=1` 搜索宽度不足且跨轴继承根本未激活**：核查 `run_c/evolver_log.json` 与 `skill_evolver_math.py:3029-3031`（`_inherit_active = args.global_inherit and md5(best_node.skill) != md5(leaf.skill)`），由于 Run C 每轮每轴仅采样 1 个候选，在 A/A 评估噪声 $\sigma \approx 2.80\text{pp}$ 下首次晋升未越过 `CI_lower > 0`（iter6 最高 `+0.0610, CI = 0.0000`），`best_node` 全程停在 `S₀`，故 **`_inherit_active` 在 Run C 全程 6 轮恒为 `False`**！Run C 实质上只是 Run A（`n_parallel=1`）的另一次随机采样重复。
2. **Run B 与 Run E 之所以总体显著，恰恰因为它们各自通过不同路径写出了显式 `meta` 规则**：检查 `run_b/best_skill_evolved.md:6-7`（在 `Option Comparison` 段塞入针对 `"One of the remaining options is correct, but a stronger result can be proven"` 的判据）与 `run_e/best_skill_evolved.md:17-22`（解除 `meta-skip` 后 `expand` 新增第 5 段 `## Meta-Option Literal-Text Matching`）。一旦解除 `meta-skip`，Run E 立即把 `meta_46` 推高到 `+18.12pp`，而 `not_meta_60` 仍为 `−1.67pp`。
3. **Overlay 并非“上游门控拒绝准入（0 donor）才未评估”，而是 83%–100% 拼出了与 `best_skill` 完全相同的文本（no-op）却照常跑满 API 评估**：Run C 中 `overlay` 和 `expand` 均为 `evaluated=6, admitted=0`；因 `select_section_donors` 硬卡 `val_ci > 0`（`skill_evolver_math.py:2491`），无晋升或单轴晋升时 `overlay` 拼出的就是 `best_skill` 本身，白白消耗 426 次调用/轮测出纯 A/A 噪声。

- **改变论文结论**：撤回 README“LiveMath full run 仍未突破 / MCQ 选择题上不 work”的片面表述。**替代叙事**：*“在 LiveMathBench 独立测试集（n=106）上，恢复并行搜索宽度（Run B, +6.60pp）与解除模块扩展限制（Run E, +6.92pp）均取得统计显著的总体提升；但分层审计证明，包含 SkillOpt 在内的所有方法在 46 道含结构性捷径的 meta 题上获得 +10.1~+18.1pp 增益，而在 60 道纯定理推理题上均无显著提升（−6.7~+1.7pp）。这表明进化器确实能自主发现并结构化利用任务中的高频决策规律，但当基准存在压倒性表面捷径时，优化压力会被捷径完全吸纳。”*
- **最小验证实验**：已完成 5 份 `L2_L3_test_results.json` 的逐题重算与分层贡献分解（见 `audit_verification.json`）。若需严格比较 Run B、Run E 与 SkillOpt 的优劣，须在同一批次下对三份冻结 skill 与**同一份 S₀ 采样（或三臂交错同题配对）**重测（当前各文件隐含的 `S₀` 通过率在 `33.65%~36.79%` 间波动逾 `3.1pp`，不可直接相减两个 `Δ` 宣称方法间优劣）。

---

### G6：原始题库 `weaker_true_label` 揭示了 LiveMath 不适合作为“数学推理进化主基准”的物理根因；不建议换 GLM-5.2 硬跑，去 meta 亦无需盲目烧预算
- **证据等级**：【事实】+【推断】
- **审点归属**：2

**底层题库解构（直接回答 README 第 96、98 行）**：
我们解析了 `data/livemath_raw/qa_202511~202602_final.json` 全部 **177 道题**的 `mcq` 原始字典，查明该基准的出题构造机制：
1. **100% 单向捷径（85/85）**：每道题底层均由 1 条原论文强真定理、1 条弱真推论（字段 `meta['weaker_true_label']`，177/177 全题存在！）及 3 条假命题（`false_labels`）构成。其中 **92 道 `not_meta` 题**保留强真定理为选项 A（共 5 选项：强真 + 弱真 + 3 假，**完全不含 meta 文本**）；而 **85 道 `meta` 题（占全库 48.0%）**直接把强真定理替换成固定句 `"One of the remaining options is correct, but a stronger result can be proven."`，**且全库 0 道题将该句作为干扰项**！因此只要选项中出现该句，它 **100%（85/85）是唯一标准答案**。
2. **为什么 S₀ 在 LiveMath 上基线极低（Run C `select71` 仅 `20.19%`）？**
   - 我们在 `run_c/s0_cache.json` 与 `run_e/s0_cache.json` 上分层计算发现：S₀ 在 **32 道 `not_meta` 题上通过率高达 `40.62% ~ 46.88%`**（超过五选一随机猜测 20% 的两倍以上），而在 **39 道 `meta` 题上通过率暴跌至 `3.42% ~ 8.55%`**（连随机猜测的零头都不到）！
   - 物理原因一目了然：在 `meta` 题中，强真定理被隐藏，剩下的 4 个具体数学选项里**真的有一条数学上完全正确的弱推论（`weaker_true_label`）**！模型按正常数学家思维证出该弱推论为真并作答，结果被判 0 分。因此，`meta` 题考的根本不是数学推理，而是“逆向揣测出题人是否藏起了原论文更强定理”的考试博弈规则；且 `classify_failure_type` 的宽泛关键词与默认兜底还会把大量普通推理错也归入 `Meta-options`，进一步淹没非 meta 诊断信号。
3. **处置裁决（放弃 vs 移除 meta vs 换 GLM-5.2）**：
   - **LiveMath 原版不适合作为评测“数学推理能力进化”的主基准**，但**绝不应事后删除已跑完的 Run A–E（含阴性的 Run C）**——事后因某些 run 为 0 或因捷径占比高就删掉整个数据集属于结果导向筛选，反而损失了极具说服力的正面诊断案例。
   - **不建议优先换 GLM-5.2 重跑原版 LiveMath**：85/85 的答案结构缺陷在题目侧而非模型侧，换后端只会重复测量“GLM-5.2 学不会/学得会吃 meta 捷径”，性价比极低。
   - **若想测试“移除 meta-option”**：注意直接删掉 `meta` 选项会导致那 85 题失去原 `correct_choice`！必须利用原始 JSON 自带的 `mcq['meta']['weaker_true_label']` 将这 85 题的正确标签重标为唯一真命题 `weaker_true_label`（变成 4 选 1 真假辨析题，另立新协议名如 `LiveMath-NoMeta`）。但在此之前，**现有的 `not_meta_60` 子集本身就已经是 0% meta 污染的五选一定理基准**，5 个方法在其上全部跨零（`−6.67pp ~ +1.67pp`）已经提前给出了高可信度答案：对于前沿 arXiv 论文级定理细节辨析，仅靠千字通用提示词启发式几乎没有可迁移的净提升空间。

- **最小验证实验**：零 API 下用 1 行规则分类器 `pick option containing "stronger result can be proven" else S₀` 在现有缓存/日志上核算出理论上限（`meta_46` 直达 `100%`），作为论文中量化“结构捷径天花板 vs 提示词自进化捕获率”的对照锚点；若仍欲验证无捷径进化，仅在 `not_meta` 题集（全库 92 题，如 `select 32 + test 60`）上跑 1 次小规模 smoke，若 `not_meta` 仍无正信号即正式封存数学准确率主线。

---

### G7：“AIME 有效 → LiveMath 移植失败”前提双重失真，应重塑泛化边界叙事
- **证据等级**：【事实】+【推断】
- **审点归属**：2 / 交叉

**核查依据（回答 README 第 97 行）**：
1. README 第 107 行把 `AIME (+0.100, CI>0)` 与 `APPS-Plus Flash (+2.68pp)` 并列为“唯一站住的正面结果”，但 `docs/math_line_background_20261126.md:93-106` 明确记录：`+0.100` 是 **AIME24 in-sample（参与演化选择的数据集）** 分数，跨年外推到独立 held-out **AIME25（`+0.019`，CI 跨零）** 与 **AIME26（`+0.026`）** 衰减高达 **74%–81%**，且本交付包未附 AIME 原始实验产物。
2. 另一方面，LiveMath 上新机制也并非“移植失败”（Run B `+6.60pp`、Run E `+6.92pp` 均在 held-out `test=106` 显著为正，只是增益落在捷径上）。

- **改变论文结论**：放弃“AIME 成功而跨 benchmark 移植到 LiveMath 失败”的叙事。**替代叙事**：*“AIME 与 LiveMath 共同标定了训练免调优提示词进化的可泛化性边界：当失败源于可跨题复用的表层协议或审题规则（如 AIME 的答案形式转换、LiveMath 的 meta 选项判据）时，进化器能稳定提取有效规则；当任务剩余错误由高度异质的单题数学构造或前沿领域定理知识主导（AIME 几何构造题、LiveMath 非 meta 定理题）时，单条全局提示词在独立测试集上的净增益趋近于零。”*
- **最小验证实验**：若论文需保留 AIME 章节，须在正文中显式并列报告 AIME24（selection）与 AIME25/26（held-out）数字及逐题救回/退化类别，不得单独引用 `+0.100` 作为泛化准确率提升。

---

## 4. 审点 1 + 审点 2 交叉审查：背后到底揭示了什么共同规律？

### G8：否定“只适用于弱模型 + 高基线任务”的伪规律；真正决定成败的是“可泛化表层错误占比 vs S₀ 成功集回归敞口”的信噪比定律
- **证据等级**：【推断】+【假说】（对候选空间容量的归因属【假说】）
- **审点归属**：交叉（1 + 2 + 3）

**对 README 第 109–113 行三个交叉设问的逐一裁决**：
1. **“是否只 work 在相对弱的模型 + 高基线任务上？”——【推断：不成立】**。反证一：LiveMath 的 S₀ 基线很低（`33.6%~36.8%`），Run B/E 依然拿到了 `+6.6~+6.9pp` 的显著测试增益，打破“必须高基线”；反证二：Flash 与 Pro 并非在同一干净门控、同一合法失败池规模下做的受控模型强弱实验。
2. **“是否只是各自独立的工程 bug？”——【推断：部分是测量/门控缺陷，但背后确有共同的方法学边界】**。Pro 的 `-3.0` 哨兵污染与单向路由门控、LiveMath Run C 的 `n_parallel=1` + `meta-skip` 确属各自实现/基准问题；但即便看最干净的切面（Pro 的 D1′ 重测回归复现 `49 > 20`，LiveMath 全方法在 `not_meta_60` 上 `≤ +1.67pp`，AIME25/26 held-out `+1.9~+2.6pp`），三者指向**完全自洽的底层机制规律**：

   设基线通过率为 $p_0$，全局候选 skill 对 $S_0$ 失败题的平均救回率为 $r$，对 $S_0$ 通过题的平均退化（回归）率为 $q$，则独立测试集上的期望净收益为：
   $$\mathbb{E}[\Delta] = (1 - p_0)\,r - p_0\,q$$
   - **可救回率 $r$ 取决于“跨题同构错误”的密度**：全局静态提示词本质上是**零参数先验偏置**，擅长修正 I/O 解析纪律、自包含接口契约、审题陷阱（如 meta-option、单位换算），无法注入单题特异的复杂算法或未见定理证明。弱模型（Flash，`1-p_0 = 27.6%`）包含大量格式/边界/基础解析失误，故同构可救空间大（`r = 275/762 = 36.1%`）；强模型（Pro，`1-p_0 = 20.2%`）基础纪律已较好，剩余失败更偏向硬逻辑与未对齐契约（`r = 166/540 = 30.7%`，其中 `NameError` 类仅 `10.1%`）。
   - **回归代价 $p_0 q$ 随模型变强而急剧放大**：Flash 的 $p_0 = 72.4\%$（`q = 201/2003 = 10.0%`，损耗 `7.27pp`，仍小于救回 `9.95pp` → 净 `+2.68pp`）；Pro 的 $p_0 = 79.8\%$（`q = 185/2136 = 8.66%`，损耗 **`6.91pp`**，超过了救回 **`6.20pp`** → 净 `−0.71pp`）！**注意 Pro 的单题退化率 $q=8.66\%$ 其实比 Flash 的 $10.03\%$ 更低，但因为 $p_0 / (1-p_0)$ 从 `2.6:1` 升到了 `4.0:1`，同样的退化率足以吞噬全部救回收益！**

- **改变论文结论**：将论文从“宣称通用自进化在所有任务/模型一致涨分”升级为更具学术深度的**机制与边界论文**。**核心替代叙事**：*“Training-free 全局技能自进化的净收益受控于救回-退化平衡方程 $\Delta = (1-p_0)r - p_0 q$：(1) 收益上限由失败分布中的跨题同构模式密度决定（对比 APPS 协议/边界纠错、LiveMath 捷径捕获与非捷径定理零增益）；(2) 当基线 $p_0 \to 0.8+$ 时，可退化基数 $(p_0)$ 远超可救回基数 $(1-p_0)$，传统的‘仅在失败集优化/无回归门控’范式（如单向路由门控或无保持约束重写）必然遭遇退化抵消。因此，强模型时代的技能进化必须从‘单全局无约束增补’转向‘全量配对保留门控 + 按接口/题型条件化注入’。”*
- **最小验证实验**：在 APPS-Plus Flash 与 Pro 的共同配对题集上直接并列展示 $(p_0, r, q, (1-p_0)r, p_0 q)$ 五元分解表（零 API 立即可出），直观证明 Pro 负净值来自盈亏平衡比 $\frac{p_0}{1-p_0}$ 从 `2.63` 升至 `3.96` 且缺乏回归门控，而非单题退化率恶化。

---

## 5. 审点 3 深度审查：设计 vs 源码实现核验与 Minimal Viable Fix

### G9：README 审点 3 实现对照表存在多处失实；源码核查发现 5 个影响竞争正确性与状态安全的实质缺陷
- **证据等级**：【事实】+【推断】
- **审点归属**：交叉（3）

我们对 `code/skill_evolver_math.py`、`code/skill_evolver_math_e.py`、`code/tf_global_v2_math.py` 进行了逐行核验，更正 README 审点 3 表格如下：

| 规格项 | README 声称状态 | 源码核查真实状态与行号证据 |
|---|---|---|
| **§3.2 两路竞争（C vs L + C vs G）与 B7/B8/B9** | `✅ 已实现（B7/B8/B9 修复后）` | **❌ 未实现真双路评估，且含 3 处逻辑反例**（`docs/phase2_issues.md:5768` 亦记录已暂停简化修复）：<br>① **单次评估混用**：`math.py:3102` 仅选单一 `_paired_parent = best_skill if _inherit_active else leaf.skill` 调一次 `eval_paired`。<br>② **B8 跨参考替换叶**：当 `_inherit_active=True` 时，`val_delta` 测的是 `C vs G`，但 `math.py:3172` 直接凭 `val_delta > 0` 替换本分支叶 `L`（未证 `C > L`）。<br>③ **多分支丧失全局资格**：当 `L ≠ G` 且 `global_inherit=False`（如 Run A/B 模式），`math.py:3197` `_has_G_evidence` 恒为 `False`，一旦某分支率先晋升 `G`，其余所有分支**永久失去争夺全局最佳资格**。<br>④ **非配对路径严重回归 bug（新发现）**：`math.py:3198`（及 `math_e.py:3363`）在 `paired_rescore=False` 时仍写 `child.val_delta > 0` 而非 `> best_val_delta`！若 `S₀=0.50, G=0.70 (best_delta=+0.20)`，一个仅 `0.60 (val_delta=+0.10 > 0)` 的平庸候选在 `L==G` 分支上会**直接覆盖 `G=0.70` 造成 10pp 倒退**！此外非 E 版 `overlay`（`math.py:3526`）未同步修改，paired 模式下仍要求边际增量 `od > best_val_delta`（门槛逐轮累加锁死连续小步晋升）。 |
| **§3.3 Crossover / Strengthen 配对一致性（B11）** | `✅ 已实现` | **🟡 协议分裂**：即使开启 `--paired_rescore`（`best_val_delta` 重置为 `0.0` 或代表 `vs G` 边际增量），`crossover`（`math.py:3258, 3398`）与 `strengthen` 仍强制调用 `eval_on(..., s0_cache)`（测 `vs S₀` 差值）再与 `best_val_delta`（`vs G`）比较，量纲完全错位。 |
| **§3.2 批内单赢家与同口径排序** | `✅ 单赢家已实现` / `❌ 同口径排序不存在` | **🟡 仅单轴内单提交，跨轴/跨算子顺序可变**：`_incumbent_locked_hash` 在 `for bi, leaf in enumerate(leaves)` 循环**内部**（`math.py:3077`）每轴重锁，轴 1 晋升后轴 2 立即面对新 `G`；同轴内 `max(key=val_delta)` 未对齐 `eval_paired` 各自丢弃 `abandoned/n_error>=k` 后的有效题集交集。 |
| **F0 `candidate_validity_gate`** | `源码更新日志：已加入 skill_evolver_math.py` | **🟡 仅在 `skill_evolver_math_e.py:408` 存在，非 E 版 0 处**；且 E 版也仅在 `overlay`（`L3687`）和 `expand`（`L3943`）两处调用，并硬编码 `skip_v2=True`（历史重复缓存复用 V2 实际上处于关闭状态，`facet_edit`/`crossover` 未接入）。 |
| **§5 `subset_admit` / `facet_group_admit` / `rescue_on_reject` / `_veto_regression`** | `🟡 默认 OFF，实际 Run A-E 从未启用` | **❌ 表述与事实相反，但存在死标志 bug**：`subset_admit` 默认 `True`，且 Run C/D/E 启动参数显式开启了全部三个标志（`run_c/evolver_log.json:760,764,767`）。**真正的问题是 `--rescue_on_reject` 在 `math.py:4101` 与 `math_e.py:4437` 中只有 `add_argument`、全文件 0 处读取（死标志）**；`_combined_rescue`（含 `_veto_regression`）仅在候选已满足整体 `CI > 0`（`admitted=True`）但未超 `best_val_delta` 的窄分支可达，对 `CI ≤ 0` 候选完全不触发。 |
| **§3.3 动态 facet 注册与 Prune** | `❌ 动态 facet 不存在；Prune 仅在 E 版` | **🟡 均在 `skill_evolver_math_e.py` 部分实现**：`--facet_adaptive`（`math_e.py:3070-3110`）实现了基于 8 个预设 `FAILURE_FOCI` 的覆盖驱动新轴注册（Run E iter2 实际触发涌现 `Meta Strategy`），但不能跳出预设 8 类发现开放新轴；`--merge_prune`（`math_e.py:3803-3862`）实现了 LIFO 删除最近 `expand` 段并配对评测，但不含两段语义合并（merge）与搜索轴停用。 |
| **§4 `eval_on` vs `eval_paired` 与 `precompute_s0`** | `✅ A1/A2 修复已应用` | **🟡 A1/A2 已修，但异常与缺失语义不对称**：`eval_on`（`tf_global_v2_math.py:500-514`）将 API 失败/超时按 `0` 分计且缓存缺失默认按 `0.0` 计（虚增 delta）；`eval_paired`（`L651-655`）则剔除双侧超时/全错题；更隐蔽的是 `precompute_s0`（`L770`）写 `max(0.0, r["pass_rate"])`，若预计算 S₀ 时某题 API 全挂（`-1`），会被**静默写成 `0.0` 数学零分永久污染缓存**！ |
| **§6 预算中止与断点恢复（C12 / C13）** | `🟡 resume 不完整` | **🔴 存在数据覆盖风险（C12）**：`skill_evolver_math_e.py:4727-4742` 中，若运行中途触发 `BudgetExceeded` 逃逸至 `main()`，由于 `_run_facet_tree` 未返回内部已晋升的 `best_skill`，外层局部变量 `best_skill` 仍停留在起点 `init_skill`（`S₀`），第 4742 行会**直接把 `S₀` 写入 `best_skill_evolved.md` 覆盖最终产物**！同时 `--resume` 不恢复 `archive`、活跃叶及动态涌现轴（恢复后退回初始 3 轴）。 |
| **§7 验收测试套件** | `❌ 代码中无一实现` | **🟡 源码内嵌 `_self_test_facet()`，但包内缺 `acceptance_test_e.py` 及真实 `_run_facet_tree` 主循环端到端竞争验收套件**（`math_e.py:4485` `import acceptance_test_e` 在本包内会 `ModuleNotFoundError`）。 |

- **最小验证实验**：构造零 API 确定性桩函数（mock `eval_on` / `eval_paired` 返回固定分数表：`S₀=0.50, G=0.70, L=0.55, C_mid=0.60, C_win=0.75`），直接驱动真实 `_run_facet_tree` 入口覆盖上述 5 个反例场景（非配对倒退、异分支夺魁、`inherit` 叶更新、`crossover` 配对一致性、`BudgetExceeded` 保全最后已提交 `G`）。

---

### G10：区分“阻断结论效度的致命伤”与“界定算法变体边界的工程缺口”；方案 A/B 对照应先过确定性语义验收再做小样本校准
- **证据等级**：【推断】
- **审点归属**：交叉（3）

**直接回答 README 第 173–175 行三个问题**：
1. **哪些 Gap 是“论文结论致命伤”，哪些不是？**
   - **致命伤（不修或不在论文中收缩声明，就会被审稿人一票否决）**：
     1. **评测与门控口径污染**（APPS-Plus 的 `-3.0` infra 混入均值、D5 空响应抹零、`eval_on_routed` 不测 S₀-pass 退化；数学线 `precompute_s0` 把 API 异常钳位为 `0.0`、历史结果缺原始 `response` 落盘）。
     2. **声称实现了某机制但代码实际未执行或语义反了**（如把 Pro 说成跑了 `facet_tree`、把死标志 `--rescue_on_reject` 当作已验证机制、在未修复 B7/B8/B11 前宣称“严格双路竞争树搜索保证了单调提升”）。
     3. **不透明的数据切分/产物血缘**（如 LiveMath 只报 Run C 隐去 Run A/B/D/E，或把 3 次中断恢复的 11-29 Run E 标成“12-01 E-修正版 1 轮”）。
   - **非致命伤（属于方法当前版本的能力边界，如实披露即不影响已测固定产物的有效性）**：
     - 缺语义级模块 `Merge`、缺搜索轴自动停用、`Strengthen` 默认关闭、动态轴仅限 8 类预设标签、非 E 版缺 `Prune`。**注意：哪怕搜索过程有次优限制，只要某个具体进化出的 `best_skill.md` 被冻结后，在严格隔离的独立测试集上用无偏配对协议测出了真实分数，该文本在测试集上的客观得分依然有效**——受限制的只是你不能过度宣称“增益归功于未实现的算子”。
2. **“Prune 缺失 + 无完整验收测试”是否意味着当前代码不能 claim 任何结论？**
   - **【推断：不意味着历史测试产物全部作废，但意味着不能在不补最小回归测试与文本消融前 claim 完整规格或机制因果】**。一方面 Pro 根本没跑数学线代码；另一方面 Run E 实际上已有 LIFO `merge_prune`。真正需要补的是针对**实际发表入口**的最小端到端竞争测试套件。
3. **是否需要做规格 §4.2 方案 A（完整双比较）vs 方案 B（共享候选样本）对照？**
   - **需要，但顺序必须是“先修跨参考逻辑 bug → 再做小规模冻结候选校准”，绝不是重跑整套 6 轮进化**。当前代码的问题不是“方案 B 共享样本带来了轻微相关性偏差”，而是**压根少算了一路比较（`L ≠ G` 时要么没比 `L`、要么没比 `G`）**！
   - 实际上，在 `L == G` 时 `C vs L` 与 `C vs G` 完全等价（0 额外开销）；仅当某分支 `L ≠ G` 时，方案 B 只需对 `C`、`L`、`G` 各采样 `k` 次（3 组而非 4 组调用，省 25%），在**共同有效题集交集**上同时算出 `Δ(C, L) = pass(C) - pass(L)` 与 `Δ(C, G) = pass(C) - pass(G)`，并用联合题级 Bootstrap（同一随机重抽题索引同时算两路 CI）显式保持相关性。

- **最小验证实验**：抽取 Run B / Run D 已落盘的 10 个真实候选（其中 `L ≠ G`），在 `select=71`（`k=3`）上各跑一次三臂同批采样（方案 B，约 `10 × 71 × 3 = 2130` calls，若复用同轮 `G` 则更省）与独立双配对（方案 A），验证两者的候选排序一致率（Spearman $\rho$）与 `CI > 0` 晋升决策一致率是否 $\ge 90\%$。

---

### G11：面向论文 Deadline 的 Minimal Viable Fix（5 步最小可行修复清单）
- **证据等级**：【推断】
- **审点归属**：交叉（1 / 2 / 3）

若论文截稿时间不允许推倒重写，只需按以下优先级完成 **4 项零 API 修复 + 1 项受控确认实验**，即可让方法与实验经得起严格审稿：

1. **Step 1（0 API，半天）：产物血缘与代码快照对齐（Manifest 封账）**
   - 将实际用于 APPS-Plus 的 `tf_skill_optimizer_appsplus.py`、v2 评测器、Pro/Flash 最终受测 `skill.md` 全文及 SHA256 纳入仓库归档；修正正文中所有跨快照分子分母、题数（177 vs 799）、单选/多选及算法名称混用；按实际已运行代码收缩方法章节描述（未启用的 `Strengthen`、语义 `Merge` 移入 Discussion/Future Work，死标志 `--rescue_on_reject` 删除或明示未启用）。
2. **Step 2（0 API，半天）：修死“静默污染分母”的三处评测/缓存门卫**
   - APPS-Plus：在训练池构建、验证门控与测试汇总入口强制断言 `agent_ok is True`（严禁 `-3.0` 进入任何均值或 `max` 比较），无原始 `response` 时禁止 `rebuild_fn_call_cache` 覆写原缓存，评测强制落盘原始 `response` 与 `extracted_code`。
   - 数学线：`tf_global_v2_math.py:770` `precompute_s0` 禁止 `max(0.0, -1)` 把 API 错误静默存为 `0.0`；`eval_on` 遇缓存缺失显式报错而非默认 `0.0`。
3. **Step 3（0 API，1 天）：修复 `_run_facet_tree` 竞争语义（ComparisonReport + 状态保护）**
   - 在每轮迭代顶部锁定 `G_locked` 与各分支 `L_locked`；当 `L_locked == G_locked` 时单次 `eval_paired(C, G_locked)` 同时产出叶证据与全局证据；当 `L_locked != G_locked` 时采用方案 B 同题集评估 `(C, L_locked, G_locked)`，在共同有效题集上分别判 `C > L_locked`（更新叶）与 `C > G_locked`（入围本轮全局候选池，轮末唯一提交最优者）。
   - 修复 `math.py:3198` 非配对模式 `child.val_delta > best_val_delta`；将 `crossover`/`strengthen` 在 `paired_rescore=True` 时统一接入 `eval_paired(..., G_locked)`；将 `candidate_validity_gate` 同步到全算子并去掉硬编码 `skip_v2=True`；修复 `math_e.py:4737` `BudgetExceeded` 异常时保留最后一次已提交的 `best_skill`（而非回退 `init_skill`）。
   - 附上 8~10 个确定性 mock 端到端回归测试脚本随代码交付。
4. **Step 4（低预算 API，核心决胜实验）：APPS-Plus 全量配对保留门控重验**
   - 在 APPS-Plus 上将门控从单向 `eval_on_routed` 改为**全题配对净收益门控**（在清洗后无 infra 的 `Val395` 上同时评测 S₀-fail 救回与 S₀-pass 回归，仅当 `net_delta > 0` 且配对 McNemar/Bootstrap 下界达标、同时按 `stdin / fncall` 分层不退步时才接受候选），并在 `Train790` 合法失败池上对 Flash 与 Pro 各跑 1 次干净版本，在独立确认集上报告完整四格表与 $(p_0, r, q)$ 分解。
5. **Step 5（0~极低 API）：数学线体面收束为“诊断与边界案例”**
   - 完整公开 LiveMath Run A–E 与 SkillOpt 的总体 L2 + `meta_46 / not_meta_60` L3 分层表（必要时补一次同批交错评测消除 `S₀` 批次波动），搭配 `85/85` 捷径证与 AIME selection/held-out 衰减分析，正面支撑论文关于“表面捷径吸纳 vs 深层异质推理边界”的方法论洞察。

---

## 6. README 待判问题逐项速查索引

| 审点 | README 核心提问 | 审查结论摘要 | 对应章节 |
|---|---|---|---|
| **1** | Pro `−0.71pp` 是强模型方法局限，还是实现有已知瓶颈修完可再测？ | 当前单配置未证净收益（救回 166 被回归 185 抵消）；存在明确门控错配（`eval_on_routed` 零退化盲区 + `-3.0`/D5 缓存污染）与小池瓶颈，**值得修完门控与评测器后再测，但不能预支“修完必正”**。 | G1, G2, G8 |
| **1** | `val (0.608)` vs `test (0.798)` 19pp gap 是否系统性偏误？gate 对强模型是否完全不可信？ | **19pp 主体是算术假象**（4 道 `-3.0` 哨兵拉低 12pp + soft/hard 混比 + `val[:100]` 抽中双倍 fn-call 题）；真正让 gate 失真的是 **`eval_on_routed` 不测 S₀-pass 回归**，改为 `Val395` 全题配对净收益门控后即可恢复可信度。 | G2 |
| **1** | 训练仅 21 题是否致命 bottleneck？pool/重采样能否弥补？ | 非方法固有绝症（全量 `Train790` 本有充足题目，是前 80 截断所致）；**重采样不能扩充错误类型覆盖**，须“扩至清洗后 `Train790` + 解除 `max_pool=12` 跨接口混压”双管齐下。 | G3 |
| **2** | LiveMath 是否根本不适合 skill 自进化？ | **不适合作为“通用数学推理提升”主证据**（48% 题目含 85/85 必对文本捷径，`S₀` 因选真弱推论 `weaker_true_label` 被判错仅 3.4%~8.6%），但**极适合作为“提示词优化自动捕获捷径 vs 真定理零增益”的诊断基准**。 | G5, G6 |
| **2** | “AIME 有效 → LiveMath 失败”对泛化叙事意味着什么？ | 该前提两端均需修正：AIME `+0.100` 是 in-sample（held-out 仅 `+0.019/+0.026`），LiveMath Run B/E 总体其实显著为正（`+6.60/+6.92pp`）但全在 `meta`；应改为按“失败模式跨题同构性”界定泛化边界。 | G5, G7 |
| **2** | 放弃 LiveMath、移除 meta-option 还是换 GLM-5.2？ | **停止在原版 LiveMath 上追加重型搜索预算，不换 GLM-5.2 硬跑，也不事后删历史结果**；保留 Run A–E 全表作捷径分层案例，最多在现有零捷径 `not_meta` 子集做轻量对照。 | G6 |
| **交叉** | 是否只适用于弱模型+高基线？还是独立 bug？还是候选空间不够大？ | 否定“弱模型+高基线”伪规律；统一机制由净收益方程 $\Delta=(1-p_0)r - p_0 q$ 决定：高基线强模型下可退化敞口 $p_0/(1-p_0)\approx 4:1$，无回归门控的全局增补必然被难题回归抵消。 | G8 |
| **3** | 哪些 gap 是论文致命伤，哪些只是工程问题？ | **测量污染、跨参考门控、代码/模型张冠李戴、缺原始响应落盘**是致命伤；缺语义 `Merge`、轴停用、`Strengthen` 未开属版本边界，如实声明即可。 | G0, G9, G10 |
| **3** | Prune 缺失 + 无验收测试是否意味着不能 claim 任何结论？ | 不否定已冻结文本在有效独立测试集上的实测得分，但阻断“完整规格已验证/某算子因果致胜”的声明；且 Pro 根本未运行该数学线代码。 | G0, G9, G10 |
| **3** | 是否需要方案 A/B 双比较对照实验？ | 先修好 `L≠G` 漏比较与跨参考逻辑，再用三臂同题采样（方案 B）与独立双配对（方案 A）在 ~10 个冻结候选上做一致性校准即可，无需重跑整套训练。 | G10 |
| **3** | Deadline 下的 Minimal Viable Fix 是什么？ | ① 归档真实 APPS 源码与受测 skill → ② 清除 `-3.0`/API 异常入分母 → ③ 修 `_run_facet_tree` 双路参考与 `BudgetExceeded` 覆盖 → ④ APPS 换 `Val395` 全题配对保留门控测一次 → ⑤ LiveMath 公开 A–E 分层表作边界诊断。 | G11 |

---

## 附录：离线复算核验运行方式

本审查配套零 API 核验脚本仅依赖 Python 标准库，可在交付包根目录直接复现本文全部统计、集合交集、哨兵值代数还原与源码静态检查：

```bash
python3 incoming/20261203_gemini/verify_audit.py
```

输出产物：`incoming/20261203_gemini/audit_verification.json`。
