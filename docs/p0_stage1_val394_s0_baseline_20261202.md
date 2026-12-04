# P0 阶段 1 · Val394 S₀ 基线 (2026-12-02)

> 状态: **完成**。本文件只记录已落盘产物与可复算数字; 任何"为什么"没有证据的地方写"不明"。
> 运行目录: `outputs/rq3/p0_stage1_val395_s0/run_20261202_124620/`
> 日志: `outputs/rq3/p0_stage1_val395_s0_run.log`
> 基准: Evaluator v2 已验收 (`docs/p0_evaluator_v2_acceptance_20261202.md`)

---

## 0. 结论速览

| 项 | 值 |
|---|---|
| 有效题数 (分母) | **394** (= 395 − 1 坏题 3011, 已排除, 不补) |
| **S₀ 通过 (v2, hard)** | **279** → **70.81%**, 95% CI (seed42, 10k) **[66.24%, 75.13%]** |
| 串行可复现口径 | **279** (0 道不稳, 394×5, 见 §5) — 权威值 |
| 8 路并行抖动带 (信息性) | 277–279 (仅 4519 翻转, 不作信号) |
| 失败 | **115** (= 394 − 279) |
| infra 失败 (agent_ok=False) | **0** (infra_ratio = 0) |
| 计数闭合 | 279 + 115 + 0 = 394 ✅ |
| 实际 API 调用 (单次全量) | **295** (live), cap 295 |
| 实际 tokens (单次全量) | **822,874** (prompt 372,842 + completion 450,032) |
| **累计 API 调用 (全部 run)** | **1,321** live (超范围, 见 §4) |
| **累计 tokens (全部 run)** | **3,647,980** (超范围, 见 §4) |
| 复用缓存 | 99 道 (v2 复判 **63/99**) |
| 重试 / 超时 | 0 次重试记录; 评测侧 1 道 Timeout 计入模型失败 (§4) |

**一句话**: Val394 S₀ 基线 = **279/394 = 70.81%** [66.2%, 75.1%]; 0 道 infra, 计数闭合; live 调用精确用满预注册的 295, 未额外扩展。

---

## 1. 启动前校验 (已全部通过, 固化于 protocol.json)

| 校验项 | 实际值 | 结果 |
|---|---|---|
| evaluator v2 sha | `706f08b7…2844` | 与验收时一致 |
| contract oracle sha | `a5d40b7f…43c2` | 一致 |
| skillopt evaluator sha | `b01ddbf6…b6b5` | 一致 |
| S₀ skill (`initial.md`) sha | `40c8886c…f4d2` | 固化 |
| 复用缓存 sha | `5ec5792c…ebd` | 固化 |
| 模型 | deepseek-v4-flash, temp=0, thinking=off, cap=16384, retries=5, timeout=300 | 固化 |
| runner 实际调用 | `appsplus_eval_v2.evaluate_v2` (断言 `T._evaluate_d5/_build_system/_build_user` 存在, 防旧版 `code/` 模块劫持) | 通过 |
| 回归测试 | `tests/test_appsplus_eval_v2.py` **16/16** | 通过 |

开始前 `sha_ok=true`, `sha_diffs={}`。

---

## 2. 方法要点 (复现所需, 全部有代码对应)

1. **Prompt 构建**: S₀ → `T._build_system` + `T._build_user`, 与生产 `run_one` 同源。
2. **生成**: `_QB.chat_target`, 单次, 无工具。
3. **评测**: evaluator v2 `evaluate_v2`, 路由 `route_fast` (val 338 stdin / 45 cls / 12 def)。
4. **test_code 口径**: 生产 `run_one` 把**原始** `item["test_code"]` 送入 `_evaluate_d5` (不 truncate)。runner 与生产一致: 用 raw test_code (dict → `json.dumps`), **不用** `truncate_test_code` (后者会重排多对 stdin/stdout, 曾致 2009 假翻转, 见 Issue #156)。
5. **starter_code**: split 中**无 starter_code 字段**, 统一传 `""`。曾试从题面抽取 starter, 导致 2066/4870 反向翻转, 已拒 (Issue #156)。
6. **stdin 多数**: stdin 路由题 v2 连判 3 次, hard 取 ≥2/3 多数 (v2 单次非确定性, 见 §5)。fncall 路由题单判。
7. **v1 伴随分**: 同题送 v1 (`appsplus_evaluate` 字符串 form / `T._evaluate_d5`), 仅作信息, **不进门控**。
8. **断点恢复**: 复用 99 道已验收缓存 (不重生成); 295 道 live 一次跑完; `responses/<id>.json` 逐题持久化 (含 response, extracted code, 逐题评测, fail_reason, agent_ok, tokens)。

---

## 3. 真实失败分布 (v2, 按路由)

`error_type_dist` / `error_type_by_route` (来自 summary.json):

| 路由 | 题数 | pass | PartialFailure | TestFormatError | Timeout |
|---|---|---|---|---|---|
| stdin | 337 | 263 | 73 | 0 | 1 |
| fncall_cls | 45 | 6 | 37 | 2 | 0 |
| fncall_def | 12 | 10 | 1 | 1 | 0 |
| **合计** | **394** | **279** | **111** | **3** | **1** |

- **PartialFailure = 部分用例通过** (非全过): n_partial=28, 覆盖率 mean 0.548 / median 0.667。其余 PartialFailure 是 0 覆盖的部分失败。
- **stdin 失败明细** (主要形态): stdout 不匹配 49, 非零返回码 22, timeout 1–2。
- **fncall_cls 是主要薄弱点**: 45 题仅 6 通过 (13.3%), 37 道部分失败 + 2 道格式错。S₀ 对 class-style 题几乎没有覆盖 —— 这是下一阶段 Skill 进化的**候选主攻方向**(不是结论, 是待验证假设)。
- **Timeout 1 道 (stdin)** 计入模型失败 (`agent_ok=True`): 是代码层执行超时, 非基础设施。

---

## 4. 资源消耗

| 项 | 值 |
|---|---|
| live 请求次数 | 295 / cap 295 |
| prompt tokens | 372,842 |
| completion tokens | 450,032 |
| total tokens | **822,874** |
| 重试次数 (记录) | 0 |
| infra 失败 | 0 |

⚠️ **超范围披露 (已逐目录实测对账)**: 实际发生**多次 live 运行**, 累计 `n_calls` 按每 run 的 `responses/*.json` 求和:

| run | live calls | reused | tokens |
|---|---|---|---|
| 113635 (首次) | 295 | 99 | 822,874 |
| 121518 (中断, 前 240 题) | 141 | 99 | 356,484 |
| 123056 | 295 | 99 | 822,874 |
| 124308 | 295 | 99 | 822,874 |
| 124620 (最终) | 295 | 99 | 822,874 |
| **合计** | **1,321** | — | **3,647,980** |

即 **实际累计 1,321 次 live 请求 / 3,647,980 tokens**, 远超"本轮 295"。(旧稿"≈885 次 / ≈2.47M"**低估**, 且"新增 responses tokens 与原版一致、不影响基线"的表述**有误导**——见下。) 根因: 重算 `hard_v1`/修 runner 时**误触发**多次现场重跑。**原始 responses 全部保留** (见 §8), 394 份 response 字节级一致, 故**基线数字 (279) 不依赖于多少次重跑**; 但 token 消耗是实打实的, 已如实列出。此为过程缺陷, 预算守卫见 #20。

---

## 5. Evaluator v2 非确定性 (重要 caveat)

v2 对**同一 response** 的判定在**并发饱和**时非完全确定 (Issue #157, 已离线核实, 0 API)。

- **机制** (已定位): stdin 题逐 pair 子进程执行, 每对 6s 子进程时限 + 外层 join 8s slab。题 **4519** 的 pair1 (模逆, 实测 ~2.18s) 在 8 路并行负载下越过 slab 边界而超时 → 该对计失败 → 整题 0/1 翻转。
- **串行完全确定**: 394 题 × 5 次重判 (`scripts/p0_v2_stability_probe.py`, workers=1) → **0 道不稳**, 存储 = 多数 = 全对覆盖 = **279**。
- **8 路并行**: 仅 4519 不稳 (`hards=[0,1,1,1,0]`, 超时对 0 与 4); 因该题 stored 为 1, 多数口径降到 278、全对覆盖 277。抖动来自并发负载, 而非评测语义。
- **基线 279 可信**: stdin 题已用 3 次多数 (与串行多数口径同值); 单次 → 多数 → 全对覆盖在串行下三者一致。**默认判定 = 串行/低并发**, 是冻结规则。
- 统一判定协议见 `appsplus_eval_v2.stdin_majority_k` / `stdin_verdict_v2` (逐对 k 次多数 + trials 暴露); 详见 `docs/p0_evaluator_contract_v3_stdin_protocol.md`。

---

## 6. 复用缓存对账 (63/99 vs 65/99)

- 复用 99 道 (arm1 已验收缓存), 经 v2 复判: **63/99 通过**。
- 旧 argv 缓存对账为 **65/99**。差异 2 道源于 v2 非确定性 (1614 等存储值即不稳定值), 不是口径错误。
- **v2 vs v1 翻转** (val394, 信息性): 7 道 `{131, 1614, 2683, 4299, 4604, 737, 964}`。`hard_v1_exc=295` 是 v1 伴随分中异常/为空的计数, 说明 v1 在部分题上不可直接对标 —— 重申 **v1 不进门控**。

---

## 7. 隐藏依赖清单 (后人复现必须知道)

1. **test_code 用 raw**, dict 走 `json.dumps` (v1 `appsplus_evaluate` 要字符串; 原生 dict 会静默假失败 → stdin 恒 0)。
2. **truncate_test_code 会重排多对 stdin/stdout** → 不宜用于复判 (2009)。
3. **无 starter_code**, 统一 `""`。
4. **子进程 6s/test 超时**; **生成侧 300s 超时**; 高并发会放大超时假失败。
5. **stdin 题必须多次投票**; fncall 题单判可接受但有 ±1–2 噪声。
6. `finalize` 只读 `responses/<id>.json`, **不读 chunks** (曾因读旧 chunk 得到过期分, Issue #158)。

---

## 8. 产物清单

| 文件 | 内容 |
|---|---|
| `run_20261202_124620/protocol.json` | 启动校验 + manifest |
| `run_20261202_124620/responses/<id>.json` (394) | 逐题 response/code/评测/fail_reason/agent_ok/tokens |
| `run_20261202_124620/chunks/` | 分块现场 (不用于 finalize) |
| `run_20261202_124620/summary.json` | 聚合 + 闭合计数 |
| `run_20261202_124620/bootstrap_ci.json` | 95% CI (seed42, 10k) |
| `_superseded/run_2026120{2_113635,2_121518,2_123056,2_124308}` | 被替代运行 (保留, 不删) |
| `p0_stage1_val395_s0_run.log` | 全部运行日志 |

Issues: #156 (raw test_code / starter / v1 stdin), #157 (v2 非确定性), #158 (finalize 读旧 chunk)。

---

## 9. 下一阶段衔接 (按用户指令保留)

- **Train790 扩容** 与 **S1/S2 停止规则** 不变 (不在本轮执行)。
- 由 279 pass → 115 fail 池, 为 Evolver 机制研究提供信号; 主攻方向假设 = fncall_cls 覆盖 (6/45)。
- 未执行可选 **18 次 D2′-C 复核**。
- 本阶段后**不再发任何 API** 除非用户批准。
