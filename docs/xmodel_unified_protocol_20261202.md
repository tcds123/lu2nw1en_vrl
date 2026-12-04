# Pro / GLM 统一数据 manifest + evaluator v2 + 判定协议 (2026-12-02, 0 API)

> 对应交接指令任务 1 (统一数据 manifest / evaluator v2 / 判定协议) 与任务 6/7 的对照口径。
> 本文件是 Pro 与 GLM **两模型、三方法 (S₀ / SkillOpt / Evolver)** 共用的权威定义。
> 数据/评测/口径缺一即不可比; 任何偏离本文件的做法须单列说明,**不得静默改写**。
> 0 API 撰写, 未发任何请求。模块 sha 与 runner `--check` 均已离线核验。

---

## 1. 数据 manifest (两模型共用, 与 Flash 的 Train790/Val394 同源)

| 项 | 定义 | 权威来源 |
|----|------|---------|
| 全集 | full 2:1:7 seed42 split, union **3950**, 两两 id 重叠 **0** | `.../appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42/` |
| 训练池 | full train **790** − 5 坏题 = **Train785** | 坏题 `{1333,5199,5743,6090,7413}` |
| 门控/验证池 | full val **395** − 1 坏题 = **Val394** | 坏题 `{3011}` |
| 正式测试池 | full test **2765** | 最终一次性评测, 冻结后见 §5.3 |
| capped split | train 80 (仅 trainer `train_size=80` 断言用) / val 395 / test 2765 | `/data/zhuldz/skillopt/data/appsplus_capped_seed42/` |

**坏题口径 (权威, 解释 A)**: `n_pairs>0 且 oracle_pass_guarded 非 null 且 < n_pairs` (参考解加入口守卫后仍不能全过 → 题本身坏, 非模型失败)。`null` = 守卫未触发 (题正常)。
- Train785 内 `5743` 在 capped80 复用位: 不发请求也不进分母。
- 保存形态缺陷 (`entry_guard_rescues` 692 / `oracle_not_full_pass` 702) **不排除**: 参考解修入口后全过 → 题有效, 照常评测并进失败池。
- 跨集近重复: train–val 仅 `3953↔3011(坏题)` (同题族) → val 无污染; test 未泄漏进训练池 (=0)。

**有效题数 (两模型一致)**:
- Train785: 有效 785; **可离线复用 = 0** (现存 `train_s0_cache` 全无 response) → 全部 **live 785**。
- Val394: 有效 394; **可离线复用 = 0** (Pro/GLM 缓存无 response 不可跨模型/跨口径复用) → 全部 **live 394**。
- 旧 Pro/GLM S₀ 是 capped train80 / val 100 子集 + **v1 evaluator** → 与新版**不可比**, 仅作历史探索记录, 不作新版比较锚点 (§6)。

> 历史 Pro/GLM 数字不能锚定新版: 模型相同但数据 (80/100 vs 785/394)、评测 (v1 vs v2)、拆分口径全变; 新版以本文件为准。

---

## 2. evaluator v2 契约 (与 Flash 冻结 Val394 同版)

| 模块 | sha256 |
|------|--------|
| `appsplus_eval_v2.evaluate_v2` | `6c3e57449e07088969458dad09dc0993a97fa471e42d2866d9e5c9f1b99b1650` |
| oracle (`appsplus_contract_oracle`) | `a5d40b7fb3af66d3ad9dc2d63e69f8ffc6ee17112b19a8fa6223d0613e5443c2` |
| `skillopt_evaluator` | `b01ddbf6968971157ce9d306a1d884fac9b22bde4e4de4c72bec9f4b42a6b6b5` |

runner 启动前校验上述 sha (mismatch 即拒启)。评测路径 (V2 / _evaluate_d5 / _appsplus_evaluate) 全 local 代码执行, **0 网络**; 生产传 **raw test_code** (`truncate=False`, `starter_code=""`)。

---

## 3. 判定协议 (stdin 3-majority / fncall single; 见 Issue #157 协议 v3)

每道题按路由判:
- **stdin 题**: `evaluate_v2` 跑 **3 次取多数** (`stdin_majority_k=3`); 避免单次 coin-flip 主导 delta。为单独复现, 保留 3 次逐次 hard + 多数结果。
- **fncall 题**: 单次 `evaluate_v2` (fncall single)。
- **hard_v1**: 同时记录 v1 evaluator (`_evaluate_d5`) 结果供对照 (仅诊断, **不进任何门控/选择**)。

**infra vs 模型失败**: API 抛异常 / `evaluate_v2` 抛非判分异常 → `agent_ok=False`, **计 infra, 必须重试补齐**, 不计入分母、**绝不进失败池**。仅成绩判分为 fail 的才进失败池。
- infra 失败率 >5% → 暂停查基础设施 (`BudgetExceeded` 视为 infra abort, 非模型失败)。

---

## 4. 复用策略

| 场景 | 是否复用 | 说明 |
|------|---------|------|
| 同模型同配置 S₀ (Train785/Val394) | **复用** | S₀ 在相同 skill (sha `40c8886c…`) + 相同 evaluator 下生成一次, 三方法共享为基线 |
| 跨模型 | **不复用** | 模型不同 → 不可比 |
| 跨口径 (v1↔v2 / 80↔785) | **不复用** | 旧 S₀ 不可作新版锚点 |
| Val 失败 → 训练池 | **禁止** | Val 仅门控/选择; 失败不用于经验生成 (#23) |
| 重跑 295 道旧 Val | **禁止** | Val394 一经冻结即不重跑 |

---

## 5. 三方法口径与比较

### 5.1 S₀ (每模型一次)
- runner: `scripts/p0_xmodel_s0_runner_v2.py --model {deepseek-v4-pro|glm-5.2} --split {train,val}`。
- Train785 live 785, Val394 live 394, eval v2, stdin 3-majority / fncall single, temp 0, cap 16384, retries 5。
- `--check` 已离线通过 (两模型×两 split: valid 785/394, sha_ok, `s0_skill_sha 40c8886c…`, reuse=0)。
- 产物: `outputs/rq3/p0_xmodel_<model>/<run>/<split>/responses/<id>.json` + `summary.json`。

### 5.2 SkillOpt (强竞争基线, 见 `docs/xmodel_skillopt_fair_protocol_20261202.md`)
- SKILLOPT 自身优化器, 同一合法数据范围 / 同一 initial skill / 同一评测契约; 预算/选择/停止预注册。
- 关键公平修正: **历史优化-评测集与 Test 重叠** = `test[:300]` 文件序前缀 + selection `val[:100]` 含坏题 3011 → 新协议 test 集合用**独立冻结的全量 Test2765**, selection 用**排除 3011 的 99 题** (§SkillOpt 文档)。

### 5.3 Evolver (每模型基于自身真实失败池, #23)
- 不在 Val 失败上套用经验; 用该模型 S₀ 在 Train785 的**真实 fail** (infra 剔除) 驱动。
- 每模型独立版本、独立目录、独立账本; 不继承他模型经验。

### 5.4 三方法比较 (配对, 每模型)
- 主对照: **SkillOpt vs S₀** 与 **Evolver vs S₀**, 均在 Val394 配对 + 最终 Test2765 配对。
- 统计: 配对 McNemar exact (b=救回, c=回归; scipy `binomtest` 双侧); bootstrap 95% CI (点估计 + sd 同时报)。
- **"不显著" 不解释为等价**; 同时报救回/回归/净额、bootstrap CI、资源 (calls/tokens)。
- Pro 历史 −0.71 pp = **新旧整体方案比较**依据, **不作单项机制因果证据**; 最终算法版本仅在 Val 选, Test 见一次。

---

## 6. 跨运行守卫 / 持久化 / 并发 (任务 8)
- 每次调用前 `BudgetGuard.reserve` (fcntl 跨运行累计账本); `--run` 必须 `--budget-cap>0` 或 APPROVED `--budget-proposal`, 否则拒启。
- 每题 response / extracted_code / usage / n_calls / hard_v1 原子持久化。
- 断点恢复: 已持久化题打 `agent_ok` 标签, 重入跳过已完成 (infra 题重跑)。
- 并发: 两模型共用网关; 限制 workers 与 RPM (限流对象各自持有但网关共享), evaluator 本地串行; 总并发受控。
- 每模型/每方法独立 `outputs/rq3/.../<model>/<method>/` 目录与 `_budget/<stage>.jsonl` 账本。

---

## 7. 0 API 核验记录
- `p0_xmodel_s0_runner_v2.py --check`: pro/glm × train/val → `sha_ok`; train valid=785 live=785; val valid=394 live=394; bad 集如上; `s0_skill_sha 40c8886c…`; reuse=0。
- evaluator sha / oracle sha / skillopt_evaluator sha 与冻结 Val394 一致。
- 本文件 0 API。
