# A.2 / A.3 源码级结论 (当前运行版本) — 2026-12-04, 0 API

指令: "本轮首先交付**当前运行版本是否存在 A.2/A.3 问题的源码级结论及必要修复方案**，不重复已完成的审计，不擅自修改正在运行的冻结算法。"

判定对象 = 当前实际运行的冻结算法，**不是仓库当前文件冒充**。运行时源码与其归档逐字节一致，且等于 git HEAD：

| 项 | SHA256 | 说明 |
|----|--------|------|
| 运行时 `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` (PID 35094 在用) | `8b6023fc…cb2b` | `git status` 干净，`git diff HEAD` 为空 → 与 HEAD `ed9b2e4` 逐字节相同 |
| 归档副本 `for_review/audit_runtime_20261204/tf_skill_optimizer_appsplus.py` | `8b6023fc…cb2b` | 与运行时相同 |

方法: `scripts/audit_runtime_a2_a3_offline.py` — 从运行时源码**逐字复刻** `eval_on_routed`(L700-736)/`keep_better`(L692-696)/`run_one` 哨兵行为/`delta` 过滤/失败池构造，用确定性 mock 跑边界用例断言实际行为。**0 API，import 运行进程之外的代码，退出码 0 = 11/11 断言全部通过**（已跑通）。

---

## 一、A.2 哨兵污染（-3.0 / agent_ok=False）— 结论: **结构缺口存在，但在当前全量数据下算术惰性；无已发生污染**

哨兵来源: `_evaluate_fn_call` 诊断早返回 (L372-391) 与 `run_one` 异常默认 (L528-529) 返回 `hard=0, soft=0.0, pass_rate=-3.0, agent_ok=False`。

| 路径 | 运行时实际行为 | 源码行 | 是否污染 |
|------|---------------|--------|----------|
| (a) val 基线均值 | `pass_rate>=0` 过滤 → 排除 -3.0 | L1337-1339 | ✅ 不污染 |
| (b) 候选 delta | 双侧要求数值且 `>=0` 过滤 | L730-732 | ✅ 不污染 |
| (c) routed mean_pass | `>=0` 过滤 | L733 | ✅ 均值不污染 |
| (c-bis) routed **列表** | **未清洗**，tie 时 `keep_better` 选中哨兵候选 → 列表内残留一条 `pass_rate=-3.0` | L692-696 平局 `cand.soft>=base.soft` 返回 cand | ⚠️ 列表侧残留（下游若直接读 routed[*] 会污染；当前下游只经均值/delta 路径, 故惰性） |
| (d) 训练**失败池** | **仅按 `hard==0` 构池**，不过滤 agent_ok → 一条 infra(-3.0) 题结构上可进池 | L1288 | ⚠️ **结构缺口**（infra 题可被当成"失败样本"喂给进化） |

**为什么当前无害 (算术惰性, 已用实盘 cache 核实)**:
- `pro_val_s0_cache.json` 共 394 行：有效 390 行（`pass_rate>=0`），哨兵 **4 行**（id 4001/4232/5445/7218，agent_ok=False）。有效集 pass_rate 均值 = **0.7970**，hard rate = **0.754**（294/390）。
- 均值侧 (a)(b)(c) 全部 `>=0` 过滤 → -3.0 已剔除；-3.0 即便混入, 量级只 ~0.04，对 delta 无实质影响。
- 失败池 (d) 结构缺口：有效失败题 = **96/390 ≈ 25%**，远高于 infra 占比 (4/394 ≈ 1%)；即失败池里几乎所有条目都是真实失败。但 96 道失败中若有 4 道 infra 被误纳, 它们会被当作"要救回的题"——当前经验池是否真被这 4 条脏数据影响需在 P1-7 经验池审计中核对（本轮不重复）。

**必要修复方案 (不在运行中改, 待本阶段边界)**:
1. 失败池构池加 `agent_ok==True and 数值 pass_rate>=0` 双条件（L1288），与均值侧过滤口径统一。**唯一需要动代码的缺口。**
2. `keep_better` 平局分支：哨兵候选 (agent_ok=False) 不应在平局时胜出（或 routed 列表写入后统一清洗 `pass_rate<0` 行）。防御性，非当前活跃 bug。

---

## 二、A.3 门控目标错配 — 结论: **确认存在 (rescue-only Oracle 上界, 回归结构性不可见)**

`eval_on_routed`(L700-736) 真实实现 + 调用路径 `L1381: eval_on_routed(val_items, S_new, s0_cache_val, stage="tf_val")`；外层 `L1382: accepted = new_delta >= best_val_delta`。

逐条对照指令 P0-3 的五问：

| 问题 | 实际实现 | 源码行 | 结论 |
|------|----------|--------|------|
| (a) 是否对每个待晋升全局 Skill **完整独立**评测? | ❌ 仅对 `hard==0`(S₀-fail) 题调候选（ThreadPool 8），S₀-pass 题**不评测**、直接复用 S₀ cache | L706-714 | **否 — 非独立全量评测** |
| (b) 是否跳过 S₀ 已通过题并复用旧结果? | ❌ **是**：S₀-pass 题 append 原 s0r，候选在这些题上的任何回归都被视为"保持" | L716-720 | **是 — 复用+零退化假设** |
| (c) 晋升依据 hard delta 还是 soft pass_rate? | `delta` 用 `pass_rate`（**soft 分数**），非 hard；`accepted = new_delta >= best_val_delta` | L730-732, L1382 | **soft pass_rate delta** |
| (d) comparator 是 S₀ / 当前最优 / 其他? | delta 逐题减 **S₀ cache**；与当前 best 的比较在**门外** L1382 完成（`best_val_delta`/`best_S`） | L730-732 + L1382-1384 | **S₀ 为 delta 基准 + best 为晋升历史门限** |
| (e) 缺失值处理 + 配对分母一致? | delta 与 mean_pass 共用同一 `pass_rate>=0` 过滤 → 分母自洽；但被排除的题（哨兵/缺失）不出现在门控 | L730-733 | ✅ 自洽, 但排除项即盲区 |

**核心错配（离线断言 A.3(i)(ii)(v) 已复现）**:
- 候选只被调用于 S₀-fail 题（mock: 100 题中 44 道 → 候选仅调 44 次，56 道 S₀-pass 结构上不测）。
- 门控 delta **只计 rescue**：构造"救回 +10 但 S₀-pass 退化 −30"的候选，门控看到 `+0.10`（Oracle 路由上界 `E[max(S₀,S_new)]`），真实独立部署净收益应为 `−0.20`。
- 即：**门控优化的是"取 S₀ 与 S_new 逐题更优"的上界，不是"把这个 Skill 单独部署"的净收益**。零退化盲区恒为 0。

**这与 Gemini A.3 同族但更精确**: Gemini 是在无运行时源码下的产品级推断；本结论是源码逐行核实，确认 `eval_on_routed` 确为零退化盲区的 rescue-only 上界，晋升用 soft pass_rate。**属于门控目标错配，非数据污染。**

**关键边界 (源码核实, 决定 A.3 影响范围)**: A.3 路由盲区**只影响"每轮 Val 选哪个 best_S 当作后续 scaffold / 进化方向"**，**不影响最终提交的 Test 结论**。原因：#48 最终 Test 评测 (L1409-1429) 走的是 **`eval_independent(test_items, best_S, ...)` 独立非路由路径**——对 **全部 2765 题**每题都跑候选（不查 test S₀ hard），并有 #123 守卫 (L1424-1429: `len!=2765` 或缺题即 SystemExit)。即：
- **Iteration 内 Val 晋升门控** `eval_on_routed`（L1381-1382）= 路由 + 零退化盲区 + soft → **A.3 发生在这一层**。
- **最终 Test 主结论** `eval_independent` + McNemar + 配对净增益 CI (L1429-1448) = 独立全量 → **已是正确的净收益口径, 无 A.3**。

因此 A.3 的实际风险 = **选错增量方向**（rescue-only 上界可能把"救多但 S₀-pass 退化多"的 skill 误判为更优并采纳作 scaffold，使后续迭代朝错误方向走），而非最终数值失真。修复 2 的意义是修正**造 skill 的方向选择**，最终 Test 仍以 eval_independent 为准。

**必要修复方案 (P1-6 全局配对净收益门控, 不在运行中改)**: 见文档 §三。

---

## 三、必要修复方案（供本阶段边界后实施，不在冻结算法内擅自修改）

### 修复 1 (低风险, 与均值口径对齐): 失败池 agent_ok 过滤
L1288 构池加 `agent_ok==True and 数值 pass_rate>=0`，与 val 基线/delta 过滤一致。**不改门控目标**，只剔除 infra 进池。

### 修复 2 (门控目标, 需预注册 + 离线验证, 对齐 P1-6): 全局配对净收益
不直接替换 `eval_on_routed`，而是**新增一个独立部署门控**（与主干并跑，不回落）：
- 对**每个待晋升全局 Skill** 在 Val394 **全量**独立评测（候选对**所有**题生成，不只 S₀-fail）。
- 配对计数: candidate vs incumbent、candidate vs S₀（rescue / regression 各计），report `net = rescue − regression`，分母 = 全 394 有效题（去 infra）。
- 选择规则: `net > 0` 才晋升（**不做每轮"统计显著"硬门**，避免未验证硬门截断进化——按指令 P1-6）。
- 用 `scripts/audit_runtime_a2_a3_offline.py` 的 mock 框架离线验证规则行为（0 API）后再接入。
- **对比**: 当前 rescue-only 上界 vs 新独立净收益，在同一组候选上量化差异（用已完成 Iter1/2/3 的候选离线回放即可, 不新增 API）。

> 按指令: 不在运行中改冻结算法。Evolver 当前在 Iter3（末轮），其 **Iter3 产物保留**，可在修复后于新门控下**离线回放**复评，无需重训——满足"保留已有有效产物、不无条件从头训练"。

---

## 四、对现有实验安排的影响

- **Pro Evolver 不重跑、不改算法**: 当前 Iter3 完成即冻结 best（`best_S` 按 `best_val_delta` 规则），产物保留；新门控评估作为**修复后离线回放**，不阻塞本轮。
- **Pro SkillOpt 20 步协议**: 不受影响（SkillOpt 走独立评测路径，不依赖 `eval_on_routed`）。
- **GLM / Flash**: 按既定协议 / 暂缓，均不变。
- **正式 Test**: 仍需 Skill 冻结前置；A.3 修复后的门控只影响 Evolver 的**选哪个 best**，不影响已冻结 Skill 的 Test 评测。

## 五、判定摘要

| 项 | 源码级判定 |
|----|-----------|
| A.2 哨兵污染均值/delta | **不存在**（源码 `>=0` 过滤） |
| A.2 失败池 infra 进池 | **结构缺口存在，实盘未证实污染**（失败 25% ≫ infra 1%）；修复 1 |
| A.2 routed 列表残留 -3.0 | 惰性（下游只走均值/delta），防御性修复 |
| A.3 门控目标 | **确认错配**: rescue-only Oracle 上界 + soft pass_rate + S₀ 复用 + 零退化盲区；**仅影响 iteration 内 Val 选方向, 不影响最终 Test (eval_independent 全量独立)**；修复 2 |
| 是否需暂停正在跑的 Evolver | **否**（末轮已近完成、产物可保留、修复后可离线回放） |
