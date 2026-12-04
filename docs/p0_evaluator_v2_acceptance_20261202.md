# Evaluator v2 验收 + 现有产物重判 + 阶段 1 预算 (2026-12-02, 0 API)

> 对应用户 2026-12-02 指令: "完成 v2 修复、回归测试及现有产物重判后，提交简明验收结果、历史实验影响范围和阶段1最终请求预算。"
> 前置: Issue #153 (harness 缺陷族) / #154 (D2′ 口径更正); 审计 `docs/p0_evaluator_fncall_audit_20261202.md`; D2′ 重做 `docs/d2p_redo_20261202.md`。
> 冻结协议未改: `tf_skill_optimizer_appsplus.py` 与 `contract oracle` 源文件**未修改**; v2 为新增模块, 带独立 hash。

---

## §A 验收结论 (TL;DR)

| 项 | 状态 |
|---|---|
| v2 evaluator 实现 | ✅ `rl/train/verl1/skill_evolution/appsplus_eval_v2.py` |
| 回归测试 | ✅ **16/16 PASS** (`tests/test_appsplus_eval_v2.py`, 含生产入口 `run_one` 端到端) |
| 冻结协议 | ✅ 未改 (只新增文件; v1 `RULES_HASH=e7a96b2aa6751b0c` 保留) |
| Issue #153 真实范围 | ⚠️ **更正**: 当前 split 上 v1↔v2 路由**完全一致**, **不存在** "52/57 stdin 被误送 fncall" |
| 历史产物重判 | ✅ Flash val100 v2 65→65 (0 flips); 兼容口径恢复 5 道假失败; Pro/GLM 缓存无 response 文本**不可重判** |
| Flash "+2.68 pp" | ❌ 逐题 response 未持久化 → **不可恢复** (仅剩 test 聚合量) |
| Val 394/99/295 + 缓存复用条件 | ✅ 复核一致, 复用资格**保留** (见 §E) |
| 阶段 1 请求预算 | ✅ **295 次** (不变; 见 §F) |

> **本文件最重要的一条**: v2 的收益来自 **fncall harness 自身缺陷修复** (B/A/C/D + 入口/比较),
> 而不是 "stdin 被误路由到 fncall"。审计文档 `p0_evaluator_fncall_audit_20261202.md` 与 Issue #153 的
> "52/57 误路由" 结论**与当前 split 数据不符** (见 §B), 属审计阶段数据版本差异; 按 CLAUDE.md 不静默改写冻结文档,
> 在此以更正声明形式记录; #153 正文追加更正 (Issue #153a)。

---

## §B Issue #153 实际影响范围 (实测, 当前 `appsplus_capped_seed42`)

### B.1 路由一致性 (v1 vs v2, 三集合全量)

v2 路由: `task_type = fncall` 当且仅当 `stdin[0]` 是 list 字面量 **且** question/starter 声明了带参函数;
否则 stdin。v2 对 "截断后 test_code" 与 "原生 test_code" 路由结果一致 (三个集合 0 差异)。

| 集合 | 题数 | stdin | fncall_cls | fncall_def | v1→fncall 中 v2→stdin |
|---|---|---|---|---|---|
| val | 395 | 338 | 45 | 12 | **0** |
| train | 80 | 71 | 8 | 1 | **0** |
| test | 2765 | 2474 | 260 | 31 | **0** |

**⟹ 当前 split 上不存在 v1 误路由**: 所有 list 字面量题都是真正的 fncall 题。审计阶段"val 57 fncall 中 52 道是 stdin 误路由"
的描述**对当前数据版本不成立**。`StdinParseError` 只在 stdin 首行恰为 Python 字面量时触发; 当前 split 不命中。

### B.2 v2 实际修复的真实缺陷 (均有回归测试)

| 类 | 缺陷 | v2 修复 | 测试 |
|---|---|---|---|
| B | 被测函数 `print(...)` 与被判定 JSON 同 stdout → `json.loads` 整体失败 | 取**最后一个**可解析 JSON 行 | T4 |
| A | 入口在 stdin 题上被 `_d5_extract_sig` 抽错 / 无参入口 | `resolve_entry(question, starter, code)` 优先题面签名 | T7/T8 |
| C | `bool` vs `int` 比较 (`True==1`) | `_v2_eq` 按值区分 bool/number | T5 |
| D | prelude 缺 `collections` 等常用模块 | prelude 预置 `collections/heapq/bisect/itertools/json/sys` | T6 |
| — | 比较过严 (尾零/浮点等合法等价) | fncall 值比较递归 list + 数值容差 | T3 |
| — | 子进程**继承父进程 stdin** → 被测程序 `input()` 挂起 → 6s 超时假失败 (重判 val100 时发现 2683/4604) | `stdin=subprocess.DEVNULL` | 重判复核 |

### B.3 对历史结论的影响

- **臂1 train 失败池 27 道**: 其中 7379/5395 是 B 类确认真假失败 (v2 恢复); 原 "仅 6 道可信真失败" 应改为
  **至少 8 道** (6 + 7379 + 5395); 1430 = bad_ref (`collections`, 参解真错, 不可恢复);
  其余 entry-guard 形态需对 Pro/GLM **原始 response** 重判才能定性, 但**逐题 response 未持久化** (见 §D), 只能作 L1 (参解交叉) 结论。
- **arm1 门控**: 基于 v1 口径; 未改历史结论, 但门控输入的评分可能低估 (真失败被 v1 判 fail 不改变方向, 假失败被 v1 判 fail 会错算 delta)。待 arm1 有 response 缓存时用 v2 复判。
- **test 291 fncall**: 参数解交叉 3 道假失败 (4270/3225/5329) 由 B 类解释; test 不用于选题, 仅最终确认时 v2 重跑。

---

## §C 离线重判结果 (0 API, 现有产物)

### C.1 Flash val100 缓存 (可复用 response, `outputs/rq3/p0_1_flash/` 重判来源)

| 口径 | pass/99 | flips vs 旧 |
|---|---|---|
| v1 (生产 `_evaluate_d5`) | 65 | — |
| **v2** | **65** | **0** (flips_up [], flips_dn []) |
| 兼容口径 (oracle 参数展开, `f(*args)`, 默认 `got==exp`) | 60 | dn = {131, 4299, 4870, 737, 964} |

- v2 与 v1 在这 100 道**完全一致** → 生产口径对这批题本来就对 (与 §B.1 无 v1 误路由一致)。
- 兼容口径丢的 5 道均为 **B 类 print 污染** 导致的 mismatch/RuntimeError → **v2 恢复 = 假失败确认**。
- 这 100 道以 stdin 为主 (67) + fncall (15); v2 重判**保留缓存复用资格** (response 是 S₀ 模型输出, 与 evaluator 无关)。

### C.2 Pro / GLM 失败池

| 池 | S₀ 缓存条数 | 失败记录 (agent_ok & hard≠1) | 可重判? |
|---|---|---|---|
| Pro test (S₀) | 2694 | 551 | ❌ 缓存仅存 hard/agent_ok, **无 response 文本** |
| Pro val (S₀) | 100 | 28 | ❌ 同上 |
| Pro train (S₀) | 80 | 17 | ❌ 同上 |

- `outputs/rq3/deepseek-v4-pro/*` 与 `arm1_test_combined/*` 的 `calls_*.jsonl` 均**不含 response/code 文本** → **不可 v2 重判**;
  需新采样 (计入阶段 2+, 不在阶段 1)。
- GLM 同理, 仅有 cache summary, 无可重判字段。

---

## §D 三类划分汇总 (确认假失败 / 真实失败 / 暂不可判)

| 样本 | 确认假失败 (v2 恢复) | 真实失败 (v2 仍 fail) | 暂不可判 | 不可恢复 |
|---|---|---|---|---|
| 参解交叉 (v2 跑 raw_solution) | 7379 5395 (B), 3606 1843 (str/list 口径), 4270 3225 5329 (test, B) | 6775 (fncall 自身坏); 1430 (bad_ref) | — | — |
| Flash val100 缓存 | 131 4299 4870 737 964 (兼容口径, v2 全过) | 34 道真失败 (65 过, 34 不过) | — | — |
| 臂1 train 27 | 7379 5395 (参解证) | ≥6 {5987 7205 3324 5449 6911 3516} + 1430 bad_ref | 17 道 entry-guard (缺 response) | — |
| Pro test 551 / val 28 / train 17 | — | — | — | ❌ response 未持久化 |
| **Flash "+2.68 pp"** | — | — | — | ❌ 逐题 response 不存在, **永久不可恢复** |

> 原则落实: **不可判 ≠ 假失败**。本文只把 v2 能实跑并通过的样本计为假失败 (参解/有 response 的缓存); 无 response 的缓存一律列"不可恢复", 不并入任何池。

---

## §E Val 394 / 99 / 295 复核 + 缓存复用资格

依据 `outputs/rq3/p0_3_val395_s0/rejudge_20261201_183452/{protocol,summary}.json`:

| 量 | 值 | 复核 |
|---|---|---|
| val 总题 | 395 | ✅ |
| 有效题 (排除 1 道不可判) | **394** (bad_excluded ["3011"]) | ✅ |
| 已有 S₀ response 缓存 | **99** (val395 前缀) | ✅ |
| 阶段 1 新请求 | **295** | ✅ (395 − 99 − 1) |
| 99 缓存复判 | v2 重判 = 65/99, 与 v1 一致 → **复用资格保留** | ✅ |
| 缓存复用条件 | (1) response 取自同 split 同题同题面; (2) evaluator 版本在复判后记录 (`protocol.json`); (3) 不跨 model; (4) 标题面/starter/test_code/truncate 口径一致 | ✅ |

> Issue #152 (split 原生 test_code 未 truncate) 已处理: 复判一律先 `truncate_test_code`; runner `appsplus_eval_runner.py` 走 `runner_v2_contract_route`。

---

## §F 阶段 1 最终预算 (不变, 重新确认)

| 阶段 | 请求 | 说明 |
|---|---|---|
| 阶段 1: val395 S₀ 补全 | **295** 次 Flash S₀ | 复用 99 缓存 + v2 重判 |
| 阶段 1 附带 (D2′-C 复核) | 6 道 Pro train residual × k=3 = 18 | 小预算, 验证失败稳定性; 可选, 不单独批准 |
| **阶段 1 合计** | **≤ 313** | 主 295 + 可选 18 |
| 阶段 2 (v2 下 arm1 delta) | 待阶段 1 结果 + 预算再批 | — |
| 阶段 3 (Train790 扩容, 完整 S₀ 失败池) | 待阶段 2 | 不固定小规模失败题数 |

- 停止规则 S1/S2 (`docs/next_round_api_budget.md`) **不变**: `n_eff<40` → 数据规模假说未被否定 → 扩容; "不显著"永不否决。
- 本轮**未发任何 API**, 未改冻结协议, 未提前实现 max_pool。

---

## §G 产物清单

| 产物 | 路径 |
|---|---|
| v2 evaluator | `rl/train/verl1/skill_evolution/appsplus_eval_v2.py` |
| 回归测试 (16) | `rl/train/verl1/skill_evolution/tests/test_appsplus_eval_v2.py` |
| Flash val100 v2 重判 | `outputs/rq3/p0_eval_v2/{flash_val100,summary}.json` |
| 兼容口径重判 | `outputs/rq3/p0_eval_v2/legacy/flash_val100.json` |
| 本验收 | `docs/p0_evaluator_v2_acceptance_20261202.md` |
| 里程碑 | `memory/p0-evaluator-v2-acceptance-20261202.md` |

**Manifest (冻结 v2 实现)**:
- `appsplus_eval_v2.py` sha256 = `706f08b7c9d03c403eeb24fb04d0f58f42c02542398fa0f5c6008900adcd2844`
- `appsplus_contract_oracle.py` sha256 = `a5d40b7fb3af66d3ad9dc2d63e69f8ffc6ee17112b19a8fa6223d0613e5443c2`
- skillopt `envs/appsplus/evaluator.py` sha256 = `b01ddbf6968971157ce9d306a1d884fac9b22bde4e4de4c72bec9f4b42a6b6b5`
- 运行环境: `/usr/bin/python3.10` (`cd rl/train/verl1/skill_evolution && PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3.10 -m pytest tests/test_appsplus_eval_v2.py -q`)

## §H 待办 / 阻塞

- [ ] 阶段 1 启动: 需用户批准 (295 次 Flash)。启动前用 manifest 校验 v2 sha 不变。
- [ ] Pro/GLM 失败池需新采样才能 v2 定性 (阶段 2+)。
- [ ] Test 集最终确认前 v2 重跑 (不用于选题)。
- [ ] arm1 若有 response 缓存, 用 v2 复判 (当前无)。
