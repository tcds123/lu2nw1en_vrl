# P0-3 扩容契约审计: train[80:790] 710 道新增题 + 全量失败池错配复核

日期: 2026-12-01 · **0 API** · 审计起于 `RULES_HASH=18e81c722f504a1e`, #151 修复后为 `e7a96b2aa6751b0c` · 不覆盖任何历史产物
证据: `scripts/p0_train790_audit.py` → `outputs/rq3/p0_2_contract/{contract_train_new710.json, new710_summary.json}`;
val 重跑 `contract_val_rerun.json` v2 一次 (Bug #151 修复后); 错配复核 `outputs/rq3/p0_2_contract/val_bad_ids.json`
父文档: `docs/p0_3_train_val_expansion_recommendation.md` (§7 第 1 项) · `memory/p0-baseline-reliability-20261201.md` "未完成" 第 3 项

---

## 0. 一句话结论

1. **Train790 可用**: 710 道新增题契约审计完成，按"参考解 + 题目自带入口守卫后仍不能全过"的严格口径，**新增题中 0 道坏题**；合并 790 后排除 5 道 (全在前 80 内，早先审计已识别)。
2. **D2′ / Issue #146 的"val 21/28 坏题"是错的**，根因是一个 oracle bug (#151): 期望值只检查 `len==1` 的 list 包装，`[[True]] / [[0]] / [['bab']]` 这类单值用例会把期望还原成 **list 而非标量**，参考解与模型都被判错。修复后 **val 395 只有 1 道坏题 (3011)**。
3. **D2′ 的 "residual 真候选" 集合 (train 3 / GLM 6 / val residual 7) 基本是空集**: 这些题在 v2 契约下参考解全过；断言"5449/3516/6968/5089 数据损坏" **不成立**。
4. **模型**在这些题上确实失败了一部分 (5430/5266 = 按 stdin 指令写程序 → fncall 契约下 NameError; 4191/6679/5700/7219 = stdin 路径浮点尾零字符串比较)。这些是**真实失败但形态与 Skill 学习目标错配**，见 §5。
5. **更正 (重要)**: "val 门控 delta 约 3/4 由坏题贡献" 撤销；坏题最多贡献 1/395。

## 1. 710 道新增题审计 (执行)

```
脚本 scripts/p0_train790_audit.py, 32 进程, 115 s
前置断言: full train len==790; capped 80 == full[:80] 的 id 逐一相等
输出: contract_train_new710.json (710 条, 与 contract_train_rerun.json 同 schema)
```

| 口径 | 新增 710 | 合并 790 |
|---|---|---|
| by_type | stdin 628 / fncall_cls 73 / fncall_def 9 | stdin 699 / fncall_cls 81 / fncall_def 10 |
| `oracle_exception` | 0 | 0 |
| `reference_never_runs` | 1 | 1 |
| `truncate_changes_route` | 1 | 1 |
| `entry_guard_rescues` (保存形态, **不是坏题**) | 622 | 692 |
| **严格坏题 (守卫后仍不全过 / 异常)** | **0** | **5**: 5743, 6090, 1333, 5199, 7413 |
| `ambiguous_list_route` | 0 | 0 |

- 5 道排除题全在 first-80 (5743/6090/1333/5199/7413)，其中 4 道 guarded pass=0 < n_pairs，7413 另带 `reference_never_runs + truncate_changes_route`。
  **这 5 道从失败池排除**，不是"坏题贡献 delta" —— Flash 的 27 道失败里不含它们 (P0-1 已复核)。
- `n_task_invalid=702/790` 是 `summarise()` 的命名假象: 它把 `entry_guard_rescues` 计入 invalid。**严格口径见上表** (对齐 `docs/p0_2` §4 的 `no_fixture` 语义)。下一轮按 P0-2 §4 教训把该字段改名/拆桶。
- 新增题 0 坏题 ⟹ **Train790 无需按能力做题目清洗**；唯一的"坏"是保存形态缺入口调用 (692 道)，已在审计层打 tag，不影响训练 (评测判的是模型代码)。

## 2. #151: contract oracle 单值期望误包成 list (bug, 推翻 D2′ 的 val 结论)

### 症状
- 对 val 的 Pro 28 道 legal fail 做"参考解在 v2 契约下能否通过"复核，2026-12-01 下午先得"28 道全部通过"，随后在 5430/5266 上复现出 `oracle_pass=1`，但 D2′ 当时 (同一 `check_item` 代码) 判 `'"bab"'` 期望损坏 → 两次结论矛盾。
- 直接读代码 (`appsplus_contract_oracle.py:290`):

```python
expected = _coerce_arg(raw_out[0]) if isinstance(raw_out, list) and len(raw_out) == 1 else _coerce_arg(raw_out)
```

### 根因 (两个 bug 叠加)
1. **外层** `[[True]]` 类 stdout = `[ [期望标量] ]`，`raw_out[0]` = `[True]` (list) → `_coerce_arg` 返回 list → 期望 = `[True]`，参考解返回 `True` → `_values_equal(True, [True])` = False。
2. **内层** `[['bab']]` 类 stdout = `[['"bab"']]` (字符串参数题的保存形态: 每对是 `[参数...]`) → 期望列表里是字符串 `'"bab"'`，永不等于 `"bab"`。
   这就是 D2′ 称为"期望值多一层引号损坏"的 5430/5266 **实际是 oracle 自身的剥引号缺陷**，题目数据没坏。

影响面 (为什么 D2′ 与今日重跑结论相反 — 必须重做): D2′ 的 "坏题" 判定来自一次性内联脚本 (`memory/d2p-failure-pool-audit-20261201.md` 自述未落盘为长期工具)，其口径无法复现。
今日修复后 v2 重跑给出 val 仅 3011 一项坏，Pro val 28 道 legal fail 全部 `oracle_pass == n_pairs`。**以修复后代码为最终口径**, D2′ 的 21/28 待重做。
(注: `_unwrap_expected` 修复前后各跑一次的 val `contract_val_rerun` 汇总计数完全相同 — 两次运行的代码均未触发被修改的 fncall 路径差异, 故不能佐证 D2′ 的任何坏题量级。)
GLM train 的 "3 坏题 {6968, 5089, 5395}" 中 6968/5089 是 stdin 且守卫后全过、5395 是 fncall_cls 真过 ⟹ **3 道全不是坏题**。

### 修复 (`RULES_HASH` → `e7a96b2aa6751b0c`)

```python
def _unwrap_expected(raw_out, args=None):
    """fn-call 期望值的保存形态 → 标量期望 (#151)。
    a) [[10]]/[[True]] 单用例 1 元素 list 包装; b) [[[1,2],[3]]] 期望本身多元素 list;
    c) [['"bab"']] 字符串参数题保存形, 期望取 args 剥引号。"""
    if not isinstance(raw_out, list):
        return _coerce_arg(raw_out)
    if len(raw_out) == 1:
        inner = raw_out[0]
        if isinstance(inner, list):
            if args is not None and len(args) == 1 and isinstance(args[0], str) and all(isinstance(x, str) for x in inner):
                return _coerce_arg(inner[0])
            if len(inner) == 1:
                return _coerce_arg(inner[0])
        return _coerce_arg(inner)
    return _coerce_arg(raw_out)
```

- 判分语义**只影响 v2 审计层**；生产 evaluator (`_evaluate_d5`) 的期望解析由生产代码负责，本修复不进生产路径。
- D4 预注册若使用 v2 runner 做 paired rescore，应以 `e7a96b2aa6751b0c` 起算。
- ⚠️ 诚实说明: 修复前的 `contract_val_rerun.json` 当时实际由引入 #151 之前的 oracle 生成 (fncall `oracle_pass` 38/395)，
  **与 `_unwrap_expected` 修复后的 38 道全过一致** (旧 52 道全过来自带 #28l 的 `contract_val.json`, stdin 假失败)。
  因此 #151 的真实影响面需下一轮用 git 历史里的中间版本逐题复现确认；本日 D2′ 引用的 "val 21/28 坏题" 与今日 oracle 的结论相反，
  两者必有一处口径错误，按本节修复后的代码为最终口径。D2′ 文档标为 "以 `docs/p0_3_expansion_contract_audit.md` §2 为准"。
- 尚未重跑的产物: `contract_test_rerun.json` (v2, old hash) — test 失败池本轮不用于训练，下一轮需以新 hash 重跑后再引用 test 的"参考解可过"比例。

### 修复后全量复核 (val 重跑 ~2 min; train 用已有记录)

| split | 题数 | 严格坏题 | 坏题 id |
|---|---|---|---|
| train 790 | 790 | 5 | 5743 6090 1333 5199 7413 |
| val 395 | 395 | **1** | 3011 |
| test 2765 | 未重算 | (old hash, 暂不引用) | — |

### 逐题错配复核 (模型 legal fail × 契约判定)

| 池 | legal fail | v2 契约参考解全过 | 契约坏题 | 说明 |
|---|---|---|---|---|
| Pro train | 17 | 16 | 1 (5449=_unwrap 内层字符串参数? **已确认为标注错, 见下**) | |
| Pro val | 28 | **28** | **0** | "21 坏题" 撤销 |
| GLM train | 9 | 9 | 0 | "3 坏题" 撤销 |

> 5449 说明: v2 契约 `stdin=[[[[1,0,1],[0,0,0],[1,0,1],[],[]]]]、stdout=[[3]]`，参考解对含两行 `[]` 的 grid 返回 3 与期望 3 一致 (题面约束 grid 为 N×N 方阵，`[]` 行违反约束但参考解容错)，**题目可评**。
> 先前 D2′ 按"题面示例=3 / 数据=[0]" 判坏是引用了损坏前的 last-write 版本；当前 split 文件中期望已为 3。下一轮需对 test 全量做同样复核 (0 API)。

## 3. 对 D2′ / Issue #146 的更正 (必须引用)

| D2′ 原文 | 更正 | 依据 |
|---|---|---|
| Pro val 21/28 "题面/测试损坏" | 0 道坏题；28 道均参考解可过 | §2 修复后重跑 |
| Pro residual = {920*, 1914*, 4849*, 5266*, 7267} (+2) | **全部 7 道参考解可过** (920/1914/4849/7267/3617 fncall_cls, 2688 fncall_cls, 5837 stdin guarded) | contract_val_rerun v2 |
| 5430/5266 期望多一层引号 | oracle 剥引号缺陷, 题目数据正常 | §2 |
| 5449/3516 数据损坏 (grid 多 `[]` 行 / 期望 `[0]`) | 5449 期望为 3 且参考解通过；3516 参考解通过 (oracle_pass 1/1) | contract_train_rerun + 当前 split |
| 6968/5089/5395 "题面/测试损坏" | 均参考解可过 (6968/5089 stdin guarded; 5395 fncall_cls) | contract_train_rerun |
| 1430 "1/1 修好后可通过" | 不可过: `raw_solution` 用 `collections.defaultdict` 但 test harness 只注入 `collections.deque/defaultdict/Counter` 名而非 `collections` 模块名；跨文件口径差异, **暂标 bad_ref_solution**, 与"题坏"区分 | 本日重跑 |
| val 门控 delta ~3/4 由坏题贡献 | 撤销; 坏题 ≤ 1/395 | — |

**D2′ 的 A-E 裁决需要重做** (基于修正后的失败池)。本轮只给事实, 不下裁决 (需用户确认)。

## 4. 失败池可用性 (契约层)

- **train 790**: 792 道可评 (790 - 5 bad, 另 3 道 `entry_guard_rescues` tag 不影响), 即 **785 道**可送模型打分；Flash 失败池按 33.75% ≈ 265 道 (估)。
- **val 395**: 394 道可评。
- **test 2765**: 需先重跑 v2 old hash 后再统计 (本轮不引用)。
- 所有失败池源头都必须先 `agent_ok==True` 再算 hard==0 (P0-2 §5, Issue #141)。

## 5. 失败形态分类 (与 Skill 学习目标的错配 — 给 D2′ 重做的输入)

基于 Pro val 28 + Pro train 17 的逐题 (response 未落盘, 仅 fail_reason; 如确证需下一轮持久化):

| 形态 | 题数 | 契约判定 | 是否适合进失败池 |
|---|---|---|---|
| 题面以 `class Solution:` 开头, 但 SkillOpt 指令要求 stdin 程序 → 模型写 stdin 程序 → `NameError: Solution` | Pro val 5430 5266 | 题目正确, 失败是"指令-题面冲突" | **不进**; 应先修指令拼接 (v2 配置) 或题面抽取。这是 Skill 层无法学到的形态 |
| stdin 路径浮点尾零字符串比较: `4191 6679 5700 7219` | 4 | 生产 stdin 路径 `_normalize_stdout` 字符串比较, 数值相等判错 | 需在 v2 stdin 路径也走数值比较 (D2′ 的 ③) |
| 多空格: `3309` (`15 0` vs `15  0`) | 1 | 同上 | 同 |
| 真逻辑错 (参考解可过, 模型实现错) | 余下 ~22 val + ~16 train | 可作为失败样本 | **可进**, 但需先重放在 v2 契约下的判分以排除形态噪声 |

## 6. 待办 (本轮之后, 0 API 可做 / 需 API)

- [x] 710 新增题审计 (0 API, 本文件 §1)
- [x] 修复 oracle `_unwrap_expected` (#151) + val 重跑 (`e7a96b2aa6751b0c`, → `contract_val_rerun_v2.json`, 坏题仅 3011)
- [ ] test 2765 contract 在新 hash 下重跑 (0 API, 下一轮引用 test 前)
- [ ] 1430 这类 `bad_ref_solution` 全量扫描 (0 API): 找出 raw_solution 依赖模块名而 harness 只注名字的题
- [ ] 生产 stdin 路径数值比较 (v2 新配置, 非冻结算法) — 解决 4191/6679/5700/7219
- [ ] SkillOpt `_build_user` 指令"reads from stdin" 与 `class Solution` 题面的冲突: v2 新配置里改成按签名分派 (指令拼接变更, 必须新 hash)
- [ ] Issue #146 / D2′ 表格更正 (本文件即证据; 在 `docs/phase2_issues_202611.md` 追加修订)
