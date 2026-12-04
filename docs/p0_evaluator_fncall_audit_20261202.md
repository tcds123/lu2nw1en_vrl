# P0 收尾 · 评测契约缺陷审计 + val395 S₀ 口径 + 复用依据固化 (2026-12-02, 0 API)

范围: 仅离线审计与文档, **未调用 API**, 未改冻结协议。
输入: `fncall_harness_probe/fncall_ref_scan_20261202.json`、`contract_*_rerun*.json`、
`p0_3_val395_s0/rejudge_20261201_183452/`、`tf-appsplus-routing-formal-20261113/train_s0_cache.json`。

参解 (`raw_solution`) 仅用于**验证 evaluator** (用户指令), 不进入 Evolver 学习。

---

## 1. fn-call harness 缺陷族 (根因)

生产路径 `_evaluate_d5` (tf_skill_optimizer_appsplus.py:414) 的路由:

```
_d5_is_fn_call_item(item):  ast.literal_eval(str(stdin[0])) 是 list → True
```

`truncate_test_code` 把每对 `stdin[i]` 都 `str()` 化; 对所有 split 题, `stdin[0]` 都被解析为 list
(即使是 `"lorem ipsum"` 这类字符串输入也会被当 list → `_evaluate_fn_call` 内部 parse 失败)。
→ **stdin 题也被 fncall harness 接管**, 而非走 stdin 路径。

发现的缺陷 (按影响):

| # | 缺陷 | 触发条件 | 实例 |
|---|------|---------|------|
| A | route 层判定: 被 `truncate` 的 stdin 字符串被当 list → 进 fncall harness。函数式 (含 `def`) 的题可被 `_d5_extract_sig` 抽出辅助函数当 entry; **纯过程式 stdin 题**在 fncall harness 内 parse 失败后由 `_run_killed` 类路径退回 stdin 执行 (实际正确) | 含 def 的 stdin 题 | val395 见 §4 分类 |
| B | per-pair driver 用 `print(_J.dumps(...))` 输出, 被调用函数自身 `print` 的输出在同一行之前 → stdout 非 JSON | 被调函数有 print | **7379, 5395, 3606, 1843, 4270, 3225, 5329** |
| C | 原生 list 的 `stdin[i]` 元素 str 化后 `ast.literal_eval` 再 `_d5_coerce_arg`, 边缘类型 (bool vs int 严格比较) | 输出 `True` vs `1` | 4870 |
| D | harness prelude 不含 `import collections` (仅 imports/deque/defaultdict/Counter) | 参考解用 `collections.defaultdict` | 1430 (参解 fail, contract 也 fail) |

B 是**最关键**: 参考解在 harness 下 `hard=0` 而 contract 下 `oracle_pass=pairs` → 纯 evaluator bug。

## 2. 全 split 参考解交叉表 (contract vs harness)

| split | fncall n | contract OK | contract OK & harness OK | **hidden defect (contract OK, harness fail)** | contract fail (truncate 影响) |
|-------|----------|-------------|--------------------------|---------------------------------------------|--------------------------------|
| train | 9 | 8 | 6 | **7379, 5395** | 1430 |
| val   | 57 | 52 | 50 | **3606, 1843** | 6775, 4870, 3571, 6992, 5473 |
| test  | 291 | 259 | 256 | **4270, 3225, 5329** | 32 道 |

test 32 道 contract fail 属 `truncate_changes_route / 原生 list 未强转` 类, 不影响本轮门控, 但**test 计入最终确认时必须先修**, 见 §7。

## 3. Val100 缓存复用审计

缓存 = arm1 `run_20261118_091052/s0_cache_val_d5.json` 100 条 (含 3011)。
在 v2 重判中, contract 只能作为**可判定性**判据 (能否可靠判定), 不能作为独立"真值":

- **模型 response 的 hard 逐题零变化** (65/99 PASS 保持); 缓存内的 response 是真实产物。
- 判定不可信项 (缓存 pass/fail 需 v2 重判才可用):
  - 5 道 fncall contract fail: 3571, 4870, 5473, 6775, 6992 → contract 判不可用 (route/契约坏), 须 v2 evaluator 重判;
  - 2 道 fncall hidden defect (B): 3606, 1843 → 参解在 harness 下 fail, 缓存共识 pass 不可采信;
    - 60 道 stdin `entry_guard_rescues`: `_d5_extract_sig` 抽到 `def ylDZo():` 类**无参题面入口**, 这些题本就是
    "主程序喂 stdin、入口无参"形态, harness 先执行主程序再调用入口 → **共形, 不构成偏差**。
    实测核验: 缓存的 78 道此类题在 arm1 harness 与 v2 重判下 **78/78 一致, 0 分歧** → 缓存判定可信。
- 7 道升级 (131, 2683, 4299, 4604, 737, 964) **全部**落在 `fncall & contract OK & harness OK` 子集, 来源可解释; 其中 4870 虽也在 arm1 文档升级列表内, 实际 contract 不通过, 应排除。

→ **结论**: val100 缓存的 response 可复用 (下一步 v2 re-judge), 65/99 数字**不得**作为基线报告值。

## 4. val395 有效题数口径

| 项 | 数 |
|----|----|
| val395 总题 | 395 |
| 契约坏题 (3011) | 1 |
| **有效题** | **394** |
| 其中已缓存 (可复用 response) | 100 (含 3011) |
| 缓存中有效题 | **99** |
| 需新增逻辑请求 | **295** (394 − 99) |

"296" 口径不存在 (395 − 99); 若把 3011 计入分母 = 395 次逻辑请求 (95 有效缓存 + 300 新) — **不采用**: 坏题不进分母 (见预算文档阶段 1)。

## 5. train 失败池实际使用量 (Task #12 的代码级核查)

- 机制: `precompute_s0` 只对 `train_all` 调用 (默认 capped 版 = 80 题), 失败池 = 这 80 题内 `hard==0`
  → arm1 实跑: 80 中 S₀-fail = 27, 全部 **used** (`train_n=80` 时 27 < 80, 无截断)。
- 27 道按 contract 逐题分类 (详见 `docs/phase2_issues_202611.md` #153):
  - **contract 全过、模型真 fail**: 6 道 (5987, 7205, 3324, 5449, 6911, 3516) → 唯一可信的失败经验;
  - **fncall evaluator artifact (B 类, 参解 pass 但 harness fail)**: 7379, 5395 → 假失败 (模型 `{"ok": true}`);
  - **stdin `entry_guard_rescues` 形态**: 17 道 → 缓存的 hard 在 harness 与"主程序+无参入口"两种调用下共形,
    但**未经独立复判验证**; 不计作已确认失败;
  - **bad_ref (参解本身 fail)**: 5743, 1430 → 不能推断模型失败。
  → 即: arm1 实际注入 Evolver 的 27 道"失败经验"中, **至多 6 道可确认为真实模型失败**; 2 道确为假失败。
- **扩容前必修**: (a) `precompute_s0` 需对完整 790 train 调用 (否则 `train_n>80` 无意义);
  (b) 修正口径下 fail pool 才可信。

## 6. 判定: P0-1 Flash 历史完整性 — **未闭合**

- 上游 `selection_eval_baseline/results.json` (100 行) 与 arm1 缓存同源评测 harness;
  → "Flash +2.68pp" 及 arm1 的门控决策**均受本缺陷污染**, 不能作为闭环基线。
- 必须的 v2 重判范围 (0 API, 复用已存 response):
  1. val100 缓存 100 条 response × v2 evaluator → 重新计数基线;
  2. arm1 其它已有 response 的 val/test 评测产物;
  3. train_s0_cache 内 80 条**无 response** → 不可复用, 需重跑 (计入阶段 1 预算或单列)。
- 修复后的 evaluator (v2) 冻结规则: 见 §7。

## 7. evaluator v2 设计与冻结建议 (本轮只记录, 不改代码)

1. **路由**: 用 `data_with_id.json` 的原生 `inputs`/`starter_code` 判定 fncall; split 文件列表型 stdin 不再作为判据。
2. **fncall**: 修 B (子进程末尾用独立文件/最后一行标记输出), A (signature 来自 starter_code/题面声明而非首个 def),
   D (prelude 补 `collections`), C (`_d5_normalize_strict` 前 bool/int 归一化)。
3. **stdin**: 固定走 stdin 路径, 禁止被 fncall harness 接管; 路由阈值写入 RULES_HASH。
   - **待修 (2026-12-02 新增, 未修)**: `_evaluate_fn_call` 对纯 stdin 字符串用例 (`stdin[0]="thing\n"`) 在
     `ast.literal_eval` 后抛 SyntaxError → 返回 `hard=0, error_type=StdinParseError` 而不是退回 stdin 路径。
     当前 contract oracle 对 val395 判定 `entry_guard_rescues 337 / clean 0` **大半由此掩盖**(主程序确实有 `def X():`
     形态), 因此"78/78 一致"只能说明合流一致, 不能说明 stdin 路径正确。**v2 必须路由到 stdin**后再评判 entry 类题。
4. 修完重新计算 RULES_HASH → 写入新实验配置; 旧产物按旧 hash 冻结、不重写。

## 8. 复用依据固化 (hash)

| 项 | 值 |
|----|----|
| 模型 | `deepseek-v4-flash` via qwen_chat, base_url `https://aimpapi.midea.com/t-aigc/llm-openai-api`, temp 0, cap 16384, thinking off |
| S₀ skill | `/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md` sha256 `40c8886c…f4d2` |
| val items 文件 | `36726ede28c9f256a535fa659511e958576371385794e577effd541f049e14ca` |
| val item_ids | `cb204a7a6277455eff09c259e262e10af26be6cedc47954b864df73f05f230a4` |
| split | `/data/zhuldz/skillopt/data/appsplus_capped_seed42` (val = val395 前缀 100; train 截断 80) |
| prompt | `T._build_system(S0_SKILL)` + `T._build_user(item)` |
| evaluator (历史) | `T._evaluate_d5` (d5_function_call_v1, RULES_HASH `…`), 已知缺陷 §1 |
| evaluator (v2, 待冻) | 见 §7, 待重算 RULES_HASH |
| contract oracle | `appsplus_contract_oracle.py` (修复后 val v2: `contract_val_rerun_v2.json`) |

完整 protocol 快照: `outputs/rq3/p0_3_val395_s0/rejudge_20261201_183452/protocol.json`。

## 9. 下一步 (依用户 item 4)

阶段 1 实际执行 (val395 S₀: 295 新请求 + 99 缓存 v2 重判) **等待预算授权**后启动;
infra 失败 >5% 暂停, 逐题持久化, 断点恢复。

## 10. Test contract 新 hash 核查 (Task #7, 2026-12-02, 0 API)

- 待核查产物 `contract_test_rerun.json`: 2765 题, 分布 `(stdin,False):2471, (fncall_cls,True):231, (fncall_def,True):31, (fncall_cls,False):29, (stdin,True):3` (与上一轮记录一致)。
- **oracle 源文件 sha256 (当前) `a5d40b7fb3af66d3ad9dc2d63e69f8ffc6ee17112b19a8fa6223d0613e5443c2`**;
  与 `contract_oracle.RULES_HASH` `e7a96b2aa6751b0c` 对应的是**路由规则版本** (v1 未变), 与之冻结, 旧产物不需重写。
- 产物 `reference_runs=False` 占比 2761/2765 → 说明本轮 rerun **未执行参考解** (与 val v2 `contract_val_rerun_v2.json` 同口径),
  磁盘上的持久产物**是契约静态/运行时不完整判定**, `oracle_not_full_pass` 类标签在本产物中不可作"真坏题"依据。
- 按 `entry_guard_rescues` 拆 stdin 失败: 2461 / 2471 为 entry-guard artifact (§7.3 的成因 —— 主程序有 `def X():`, 回合内被 fncall harness 接管);
  纯 stdin 失败 **10 道**: `881, 5881, 4850, 4766, 3694, 2124, 2582, 3116, 7324, 3282` —— 均 `defects=oracle_not_full_pass`,
  `fail_examples` 仅 `pair 0: ` 为空串, 疑 StdinParseError / 空预期宽恕, **仍需 v2 evaluator 实跑复现, 不能直接判为坏题**。
- fncall 失败 29 道 —— **不得用此产物当假失败审计依据**; 已用**动态**产物复查:
  - Hidden B 类 (参解 pass / harness fail): 4270, 3225, 5329, **与 `fncall_harness_probe/fncall_ref_scan_20261202.json` 一致** (test 3 道)。
  - 补充: train 710 道契约审计 (`contract_train_new710.json`) 非 entry-guard 失败 8 道, 明细 `outputs/rq3/p0_2_contract/train_new_non_eg_fails.json`:
    - 4 道 stdin (`6090, 1333, 5199, 7413`): `fail_examples = pair 0:` 为空串, 与测试 10 道纯 stdin 同类 (StdinParseError 嫌疑);
    - 4 道 fncall_cls (`5618, 5511, 3280, 937`): `fail_examples` 为**参考解运行时运行时错误** (`numberWays`/`minMalwareSpread`/`numTriplets` 调用栈) —
      即参解本身在该参数下崩溃, 属 **bad_ref** 候选, 与 harness 缺陷无关; 需 v2 实跑复现。
    - 结论: 本轮"未跑参解"口径下 937 的"空串"与 3 道 runtime 并不矛盾 (fail_examples 仍记录 runtime 输出, `reference_runs` 标记只在 `_top_level_free` 路径写);
      8 道全**不计入本轮坏题数**, 待 v2 复判。
- **结论 (Task #7)**: (a) 当前 oracle 源哈希已记录, v1 RULES_HASH 与之一致, 历史产物无需重写;
  (b) 该 test 产物只能用作**结构/路由计数**, 不能作坏题审计; (c) test 题**不用于**选题/写 Skill/调门控;
  (d) 最终 test 一次性确认前须以 v2 evaluator 新 RULES_HASH 重跑 10 道纯 stdin + 29 道 fncall; 并复判 8 道 train710 非 entry-guard 失败 (4 runtime / 4 纯 stdin)。
  本项**已核**, 未引入任何新 API, 未改冻结协议。

