# P0-2 数据与评测层统一修复报告

日期: 2026-12-01 · **0 API** · 不改冻结算法 `tf_skill_optimizer_appsplus.py` · 不覆盖任何历史结果
产出: `appsplus_eval_runner.py` (`runner_v2_contract_route`) · `appsplus_contract_oracle.py` · `scripts/p0_fixture_runner.py`
证据: `outputs/rq3/p0_2_contract/{contract_{train,val,test}.json, replay_{train,val}.json, fixtures/}`

> 边界 (用户指令原文): **"raw_solution 仅用于验证 evaluator，不注入 Skill 学习。凡改变模型实际输入的修复，必须记录为新实验配置。"**
> 本报告中的一切修复都发生在**新的评测配置**里；历史 run 的结论不被改写，只被标注口径。

---

## 1. 修的到底是什么 (五个根因 → 五个修复)

| # | 根因 (Issue #28 系列) | 现象 | 修复 | 落点 |
|---|---|---|---|---|
| ① | 路由靠猜测：`isinstance(ast.literal_eval(stdin[0]), list)` 判 fn-call | 题面是管道题但样例恰为列表 → 被送进 fn-call harness → 假失败 | 按题目契约路由：题面签名（带参）+ 管道提示词 + starter 签名（`oracle.route`） | `runner.route_item` |
| ② | fn-call harness 在 driver **import 时**执行参考解 `__main__` | 参考解被"顺带"跑一遍 → 假通过 / 假失败 | 子进程只调用函数本体；参考解入口守卫只用于 oracle 校验 | `oracle.run_fncall` |
| ③ | `subprocess.run(timeout=)` 只杀直系子进程 | 参考解 fork 后抓 stdout 管道 → **超时形同虚设**（实测一题跑满 10 分钟） | `start_new_session=True` + 超时 `os.killpg(SIGKILL)` + 5 s 回收 | `oracle._run_killed` |
| ③′ | `run → Popen` 改写时漏了 `input` 隐含的 `stdin=PIPE` (#28l) | 全部 stdin 用例读输入即 EOF → 参考解与变异体一起判 fail | 显式 `stdin=PIPE` + 自管 encode/decode；审计全部重跑 | `oracle._run_killed` |
| ④ | `raw_solution` 保存形态常缺入口调用（`def x():...` 末尾无 `x()`） | 该题参考解从不执行 → 正例夹具不可用 | 打 tag `entry_guard_rescues` 并**显式注明这不是坏题**（见 §4） | `oracle.check_item` |
| ⑤ | infra 失败与模型失败同笼；response 不落盘 | `agent_ok=False` 恒记 hard=0；历史无法重评 | `make_record` 显式 `agent_ok/infra_error`；`persist_record` 落 response/extracted_code/逐题结果/版本哈希；`JsonlResume` 断点续跑 | `runner.make_record / persist_record / JsonlResume` |

## 2. 新 runner 契约 (`runner_v2_contract_route`)

与生产的差异**只有三处**（其余逐行对齐 `_evaluate_d5`）：
1. 路由按契约（①），不再按 `isinstance(list)` 猜；
2. **不使用** `apply_entry_guard` 处理模型作答 —— 被测代码按原样判分，修 bug 不能顺手改被测对象；
3. 返回值多带 `route / route_evidence / rules_version / rules_hash`，`hard/soft/pass_rate/fail_reason/error_type/code` 与生产完全一致。

另外两处工程加固（不影响判分语义）：生产模块按**绝对路径**加载（`code/` 下有一份同名 720 行旧版，`sys.path` 顺序不同会静默解析到它，见 #28a）；缺 `_evaluate_fn_call` 直接 `ImportError`，拒绝静默降级。

**版本哈希**: `RULES_HASH` = runner + oracle + 生产 evaluator 三份源码的合并 SHA256（截 16 位）。每条结果记录都写入该哈希，跨版本结果不可混算。

> ⚠️ 哈希会随源码变化：`d7d5047b99427aef`（P0-1 复核时）→ `3c09029b10ef07a4`（③④）
> → `b6fdcc2d4826028f`（③′ = #28l stdin 修复）→ **`18e81c722f504a1e`**（③′ + `empty_expected_leniency`
> 探针 + `entry_guard_rescues.rescue_reason`，即本报告 §3/§4 数字的产出哈希）。
> - `3c09029b10ef07a4` 与初版在**判分语义**上无差异（③只是把超时真正生效，④只是改名），但它**不能**用在新审计上：
>   它带着 #28l，stdin 题一律假失败（`contract_{train,val}.json` 即此版本产出，已作废、只留作证据）。
> - `b6fdcc2d4826028f` 与 `18e81c722f504a1e` 判分语义相同，差异只在 audit 层新增的两个 tag。
> - **`18e81c722f504a1e` 是 v2 配置的正式哈希**（`contract_{train,val,test}_rerun.json`、`fixtures/*` 均由此产出）。
> 凡引用 `rules_hash` 的地方必须按版本分组；历史结果一律保留原哈希，不回填。

## 3. 回归夹具 (raw_solution 正例 + 变异反例)

设计: 每道"参考解在加守卫后能全过"的题生成 1 个正例 + 至多 3 个变异反例
（`empty_main` 空程序 / `const0` 首个常量改 0 / `or_true` 首个 if 条件 `or True`）。
**判定 `harness_ok` = 正例全过 且 至少一个反例被拒** —— 不要求所有反例都被拒：`const0`/`or_true` 是
文本变异，对大量题本来就是**语义等价程序**（常量或分支不影响输出），它们活着不代表 harness 坏。

| split | 可做夹具 | 跳过 (参考解不可用) | 正例全过 | `harness_ok` | 反例拒绝率 (empty_main / const0 / or_true) |
|---|---|---|---|---|---|
| train | 78 | 2 | **78 / 78** | **78 / 78** | 78/78 · 46/72 · 56/76 |
| val | 389 | 6 | **389 / 389** | **389 / 389** | 389/389 · 259/364 · 242/382 |
| test | 2726 | 39 | **2725 / 2726** | **2722 / 2726 (99.85%)** | 2723/2726 · 1869/2567 · 1637/2682 |

（分母 = 该题实际生成的该族反例数；某族变异对某些题无改动时不出该用例。）

- train / val 结果：**正例 100% 通过 + 每个反例族都有题被拒 → harness 与"题目真值"一致**。
- test 的 4 道异常：`3432 5380 1565 4969`，1 道正例不过 + 3 道 `n_positive_pass_but_no_negative_rejected`
  （全部反例都没被拒 → harness 对这三题无区分力）。未逐题归类，留作下一轮。
  这类题 harness 无法区分"对"与"任何答案"，需要在失败池/门控里打标而非删除（它们是有效的模型失败来源）。
### 3.1 test 的正例失败 — 根因是 `_run_killed` 丢 stdin (#28l)，不是数据问题，也不是夹具正例未加守卫

首轮 test 夹具报出 **2454 / 2720** 道 `positive_ok=False`；**同样有问题的 val 夹具当时反而是 387/387**
（val 的夹具跑在 #28l 修复之后，test 的跑在之前 —— 这正是"同一 bug 两个 split 表现相反"的来源）。
`contract_test.json` 里 2474 道 stdin 题**只有 5 道** `oracle_pass>0` —— 空前一致，指向执行层而非题目。

**归因过程（含一次错误归因，如实保留）**：

| 假设 | 结论 |
|---|---|
| H1 参考解在 test 用例上真错 | ✗ 参考解加守卫后直接 `subprocess.run(input=...)` 输出正确 (2801: `2\n1\n`) |
| H2/H4 路由或 stdin 形态不一致 | ✗ 与 `truncate_changes_route` 无关，失败面 = 全部 stdin 题 |
| H3 超时/多进程 | ✗ 0.57 s/题，无超时 |
| H0a 夹具正例没带守卫（初版归因） | ✗ **反证**：改正例为 guarded 后数字仍是 266/2720；guarded 参考解走 `run_stdin` 仍报 `EOFError: EOF when reading a line` |
| **H0b `_run_killed` 没给 `stdin=PIPE`** | ✅ 根因 (#28l) |

- `_run_killed` 用 `subprocess.Popen`（为 #28i 的 killpg），但 **Popen 不像 `subprocess.run` 那样在 `input=` 非空时自动给 `stdin=PIPE`**；
  子进程继承父进程 stdin（无输入）→ 所有 stdin 用例读输入即 EOF；`text=True` + `input=str` 的 `TypeError` 又被吞成"运行失败"。
- 「正例改为 guarded」是**正确且必要**的改动（正例必须是评测器实跑形态），但它**不是**这次假失败的原因，已保留。
- **生产评测不受影响**：`appsplus_eval_runner.evaluate` 的 stdin 路径直接调 `skillopt...evaluator.appsplus_evaluate`，
  那里是 `subprocess.run(input=..., timeout=...)`，stdin 正确喂入 → **Flash +2.68 pp / Pro 的判分不经此路径**。
  受影响范围仅限本轮的 contract / fixture 审计，已用修好的代码重跑（旧文件保留不覆盖，见 §7）。

修复后 val / test / train 全部重跑（`RULES_HASH=18e81c722f504a1e`），数字见 §3 表
（以 `fixtures/fixtures_{split}.json` 的 summary 为准）。**旧 fixtures_val.json（14:20）与 fixtures_test.json（14:47）
是修复前版本，已被覆盖 —— 其中 val 387/389 与 test 266/2726 的分裂全部由 #28l 造成，不存在"test 数据面更差"。**

> 附带发现（另记 #28m）：`_norm_stdout` 把"空输出"与"空期望"判等。加探针 `_empty_program_passes` 后实测
> **train 0 / val 0 / test 2**（2284、501）。生产 stdin 路径 `evaluator.py::_run_one` 额外查 `returncode`，
> 只有"正常 exit 0 且不输出"才命中 → 影响面 0.07%，**不改判分函数**，只在 v2 per-item record 带 tag。

## 4. 契约审计的更正 (重要：必须先纠正上一轮的一个计数)

上一轮 `check_item` 产出一个名为 `entry_guard_full_pass` 的 tag，**很容易被读成 "guarded_fail"**。
实际口径是：参考解在**模块层从不执行**、加上题面声明的入口调用后**全过**。
它描述的是"**参考解的保存形态缺入口调用**"，**不是"题目坏"**——评测器判的是模型的代码，
模型代码里有没有入口调用与判分无关。

| split | 题数 | `oracle_not_full_pass` | `entry_guard_rescues` (never_called / crashed_before_entry) | 加守卫后全过 | 实际做不成正例夹具 |
|---|---|---|---|---|---|
| train | 80 | 72 | 70 (69 / 1) | 78 | **2** |
| val | 395 | 343 | 337 (336 / 1) | 389 | **6** |
| test | 2765 | 2500 | 2461 (2457 / 4) | 2726 | **39** |

- "加守卫后全过" 比 `entry_guard_rescues` 大：后者只在**模块层从不执行/提前崩**时判定，而多数 fn-call 与部分 stdin 题的参考解
  本来就跑到了入口（`reference_runs=True`），它们不在 rescue 统计里但可以做夹具。
- `rescue_reason` 两种：`never_called`（模块层无执行，纯保存形态问题）/ `crashed_before_entry`（模块层有代码但崩在入口前）。

- 已改名 `entry_guard_full_pass` → `entry_guard_rescues`，并在 `check_item` 里写清语义；
  `contract_test.json` 里的历史 tag 已同批改名（纯标签，不动任何判分字段）。
- **对 P0-1 的影响**：P0-1 里 test 的 "guarded_fail 15 道" 指的是 `make_fixture(...) is None`
  （参考解加守卫仍不能全过）的口径，与本表 "45" 的口径不同（后者含 `_check_with` 超时/异常等更宽的情形）。
  **P0-1 的结论不变**（缺陷集合 15 道，触及救回/回归各 2 道，敏感性 +2.691 pp），但引用时须注明采用了哪个口径。
  P0-3 文档中 "test guarded_fail 15~18 / train 2 / val 3" 同理，以 **fixture 口径**为准。
- **教训**: tag 名必须能自解释。下一轮所有"题目自身不可验证"的统一进 `no_fixture` 一个桶，
  由 `make_fixture` 的口径单点定义，不再散落多个近似名。

## 5. 证据持久化与续跑

每条记录 (`persist_record`) 至少含：

```
id, stage, difficulty, skill_hash,
response, extracted_code,                     # ← 这是历史缺失的两项
eval{hard, soft, pass_rate, fail_reason, error_type, route, route_evidence},
hard/soft/pass_rate/agent_ok/fail_reason/infra_error,
usage, delay_s, rules_version, rules_hash
```

- `agent_ok = (err is None)`：生成失败（超时/429/空响应）→ `agent_ok=False, error_type=Infra`，
  **不得计入失败池**（用户指令："基础设施失败不是模型解题失败，不得进入失败池"）。
- evaluator 自身抛异常 → `error_type=EvaluatorException`，**显式记录**，不吞成 0 分。
- `JsonlResume` 按 id 去重，只保留最后一次；中断后续跑不重复计费。
- 生产 evolver **尚未接入** `persist_record`（冻结算法本轮不改）。接入方式是下一轮在**新实验配置**
  里替换 evolver 的评测调用点，不改算法逻辑本身 —— 预注册见 D4 文档 §4。

## 6. 新实验配置 = manifest v2 (不覆盖历史)

| 项 | v1 (历史，冻结) | v2 (新配置) |
|---|---|---|
| evaluator | 生产 `_evaluate_d5`，`isinstance(list)` 路由 | `runner_v2_contract_route`，契约路由 |
| 超时 | `subprocess.run(timeout=)`，对 fork 无效 | 进程组 kill（③） |
| 记录 | 仅汇总 + `response_chars` | 逐题 record（含 response/extracted_code） |
| 结果目录 | `outputs/.../<run_id>/` (不可变) | `outputs/rq2/<run_id>_v2/`，run_id 带 `-v2` 后缀 |
| rules_hash | `d7d5047b99427aef` | **`18e81c722f504a1e`** |

规则: **任何改变模型实际输入的修复**（路由、指令拼接、截断策略）只能出现在 v2；
v1 目录只读。跨版本比较必须在报告中显式声明两版口径，不做隐式合并。

## 7. 验证状态

- [x] 超时修复：fork+死循环的正例在 2.01 s 被整组杀死并返回 `Timeout`，无孤儿进程；正常用例 0.05 s 返回。
- [x] val 夹具 389/389 正例全过、389/389 `harness_ok`。
- [x] train 夹具 78/78 正例全过、78/78 `harness_ok`。
- [x] test 夹具 2726 道完成：2725 正例全过、2722 `harness_ok`；4 道异常 `3432 5380 1565 4969` 待下一轮逐题归类。
- [x] 三个 split 的 contract 审计已全部在 `RULES_HASH=18e81c722f504a1e` 下重跑 (旧文件保留未覆盖)。
- [ ] 生产 evolver 接线（需新实验配置，下一轮）。
- [ ] 710 道新增 train 题的契约审计（P0-3 §7，0 API，下一轮）。

## 8. 未做 / 不做 (如实)

1. 不改 `tf_skill_optimizer_appsplus.py` 一行（用户指令）。
2. 不用 raw_solution 修正任何 model response 的判分（指令："raw_solution 仅用于验证 evaluator"）。
3. 不复用历史 Arm1/S₀ 的 val response 重跑门控（未落盘，不可还原）。
4. 夹具只验证 harness 的**区分力**，不证明 harness 的正确性 —— 正确性靠与生产 evaluator 的同契约对齐
   （`hard/soft/pass_rate` 由同一函数返回）。
