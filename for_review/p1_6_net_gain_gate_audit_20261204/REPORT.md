# P1-6 净收益门控前置分析 (0 API, 离线)

日期: 2026-12-04
范围: 仅离线分析 + 方案设计。未启动 API, 未修改 PID 35094 正在运行的 Evolver, 未触碰 Iter3。
运行时身份: `tf_skill_optimizer_appsplus.py` SHA `8b6023fc…cb2b` == git HEAD `ed9b2e4` (干净)。

---

## 1. 已确认的事实 (源码 + 实盘产物逐项核实)

### 1.1 当前门控是"纯 rescue", 回归结构性为 0
`eval_on_routed` (L700-736) 只对 **S₀-fail 题**跑候选:
- `fail_items = [hard==0]` (来自 s0_cache), 候选 `run_one` **只在这些题上调用**;
- merge 时 **S₀-pass 题直接 append `s0r`, 候选从未在该题上评测** → 若 S_new 在 S₀-pass 题上把对的做错, 门控**看不见**;
- delta 计算 (L730): `r["pass_rate"] - s0_cache[id]["pass_rate"]`, 仅在 routed(=S₀-fail)集合上求和 → **纯 rescue 计数, 回归恒为 0**。
- 文件头注释 (L19-21) 自己写明: "纯 rescue 计数, regression 结构性为 0。gate `new_delta >= best_val_delta` 在路由下..."

→ 结论: 现行 gate 优化的是 **rescue**, 对 **regression 完全盲**。这是 A.3 已指出的盲点, 但它不只影响方向选择, 它就是稳态: **门控接受的"新高"可能整体净收益为负**。

### 1.2 门控判据 (`main` L1381-1388)
```python
new_pass, new_delta, _, _ = eval_on_routed(val_items, S_new, s0_cache_val, stage="tf_val")
accepted = new_delta >= best_val_delta   # 仅比较 routed rescue delta
if accepted: best_val_delta, best_S = new_delta, S_new
S_global = S_new                          # 无论是否接受都在推进脚手架
```
- 第 3 个返回值 `len(routed)` 与第 4 个 `routed` 被调用方**丢弃** (下划线);
- 门控看不到逐题候选结果, 也无回归信息。

### 1.3 训练侧 delta 同样只有 S₀-fail 题, 且用 S₀ pass 作基线
- 训练池 L1288: `fail_items_all = [it for it in train_all if s0_cache_train.get(id,{}).get("hard",0)==0]` — **只过滤 hard==0, 不过滤 pass_rate / agent_ok**。
- `rollout_group` (L1358-1361) 对每题: `s0_pass = s0_cache_train.get(id,{}).get("pass_rate", 0.0)`; 变体 delta (L627) = `pr - s0_pass`, 其中 `pr = pass_rate if pass_rate>=0 else 0.0`。

### 1.4 【关键缺陷】14 条基础设施异常题混入训练池, 且被以 +3/+4 虚高 delta 训练
`train_s0_cache.json` (777 行) 拆分:
| 类别 | 数量 | hard | pass_rate | agent_ok | 进池? |
|------|------|------|-----------|----------|-------|
| 健康通过 | — | 1 | ≥0 | True | 否 |
| **真实算法失败** | **170** | 0 | 0.0 ~ 0.667 | True | ✅ 是 |
| **INFRA (TestFormatError)** | **14** | **0** | **-3.0** | **True** | ❌ **错误进池** |

- 14 条 sentinel id: `[65,142,261,264,1801,2982,3379,3837,4301,4801,5998,6038,6694,7159]`, 全部 `fail_reason` 以 `TestFormatError` 开头 (含 `StdoutParseError: malformed node`)。
- **注意 `agent_ok=True`**: 这些题 agent 正常返回, 是**测试用例解析失败**(基础设施), 不是模型失败。所以 **仅加 `agent_ok==True` 过滤无法剔除它们** —— 必须用 `pass_rate >= 0` 过滤。
- **污染后果**: `s0_pass = -3.0` (未截断), 变体 `pr` 在 [0,1]。日志实证训练时出现 `best_delta=+3.000` / `+4.000` (id 142/261/1801/7159/3837/2982 各一次)。即:
  - 这些题的 delta = 真实 pass (0~1) **减去 -3.0 哨兵** = **+3.0 ~ +4.0 的虚假奖励**;
  - 训练池被这些"永远最大 delta"的假信号主导 (rescue 角度它们"救了 4.0"是最强的), 蒸馏/合并时错误经验被过量加权;
  - 这些题被 B 评测时也输出 sentinel(若候选也 TestFormatError)→ 截断为 0 → +3.0 假信号。

→ 这是 **ablation pool 的数据契约漏洞**: 基建失败被当成"可救回难题", 并以错误基线给出巨大正向奖励。

### 1.5 Val 侧重算
- `pro_val_s0_cache.json`: 394 行, 其中 **4 条 sentinel** (id 4001/4232/5445/7218), 390 有效; 有效集 hard 294/390, mean pass 0.797。
- `eval_on_routed` 用 `deltas = [r["pass_rate"] - s0_cache[id]["pass_rate"] for r in routed if r["pass_rate"]>=0 AND s0_cache[...]["pass_rate"]>=0]` (L730-735 过滤双侧 `>=0`) → **sentinel 在 gate 的 delta 里被"静默剔除"** (不是计 0, 是不计)。这与训练侧 (未过滤, 用 -3.0) 口径不一致。

### 1.6 运行态 / 产物现状
- PID 35094 存活 (`--train-n 70 --iters 3 --g 4`), Iter3 运行中。
- Iter1 gate: `+0.0771 ACCEPT` → best_S = skill_iter1 (3874 chars)。
- Iter2 gate: `+0.0651 KEEP PREV` (skill_iter2 3142 chars 未采纳)。
- run_dir `run_20261203_141709/` 只有: `skill_iter{1,2}.md`, `experience_iter{1,2}.md`, `s0_cache_{val,test}_d5.json` —— **无任何逐题候选生成/评测结果**。

---

## 2. 当前方案存在的问题 (汇总)

1. **门控只看 rescue, 回归不可见** (1.1): 接受一个"新高"可能整体净收益 ≤ 0。这是 A.3 盲点从"方向选择"扩散成"稳态"。
2. **失败池契约漏洞** (1.3/1.4): `hard==0` 单条件过滤, INFRA (`TestFormatError`, `pass_rate<0`) 进池; 且 `agent_ok` 过滤**不够**(它们 `agent_ok=True`)。
3. **训练 delta 虚高** (1.4): 哨兵 -3.0 未截断, 制造 +3/+4 假奖励, 训练/蒸馏被污染。
4. **训练/门控口径不一致** (1.4 vs 1.5): 训练用 -3.0 未过滤, 门控双侧 `>=0` 静默剔除 → 同一道题在两处语义不同。
5. **逐题候选结果不落盘** (1.6): 门控返回值被丢弃, 事后**无法复盘**哪个 S₀-pass 题 regress 了、哪个 S₀-fail 题被救。

---

## 3. 历史产物能否支持"完整独立净收益"的离线复评?

**不能。** 缺口明确:
- run_dir 里**没有逐题候选结果**: 既无 S₀-pass 题上的候选评测, 也无 S₀-fail 题上的逐题候选 pass (只有聚合标量 `new_delta`)。
- 仅有: S₀ turn1 缓存 (含 14 train sentinel / 4 val sentinel)、3 个 skill 文本 (S₀, iter1, iter2)、聚合 gate 标量、experience_iterN。
- 要算**独立部署净收益** = 在 val 全集上同时评测 **rescue (S₀-fail→pass)** 与 **regression (S₀-pass→fail)** → **必须对每个 skill 在 val 394 全集 (含 S₀-pass 题) 重跑候选 B 生成 + 评测**。现有缓存只覆盖 S₀ turn1, 不含任何候选的 S₀-pass 题结果。

→ **离线无法重建净收益, 只能拿到 rescue 聚合值。**

---

## 4. 下一版本门控建议 (最小充分, 不过度设计)

原则: **提高真实净收益, 同时尽量保留救回能力; 不加逐轮硬性显著性门** (n=394 val, 单轮 CI 太宽, 硬门会把真收益卡掉)。

### 4.1 数据契约修复 (先做, 零成本, 最优先)
- **失败池过滤** (L1288): 由 `hard==0` 改为 `hard==0 AND agent_ok==True AND pass_rate>=0`。
  - `pass_rate>=0` 是剔除 14 条 TestFormatError 的**必要条件**(它们 agent_ok=True)。
  - 这直接移除 +3/+4 假奖励来源。
- **训练 delta 哨兵处理**: 既然池已过滤 `pass_rate>=0`, `s0_pass` 不再会是 -3.0; 但仍建议在 `rollout_group` 内加断言 `s0_pass>=0`, 防止未来回归。
- **口径统一**: 训练与门控都用"双侧 `pass_rate>=0` 才计" 或都用同一截断规则 —— 当前训练未截断、门控静默剔除, 统一成 **"任一侧 <0 → 该题不进任何 delta"**。

### 4.2 逐题候选结果落盘 (让净收益可观察)
- `eval_on_routed` 改为对 **val 全集** (不只 S₀-fail) 跑候选, 返回逐题 `{id, hard_before, pass_before, pass_after, rescued, regressed}`;
- gate 用它算 **net_delta = rescue_count − regression_count**, 而不仅 rescue;
- 全 394 题 candidate 评测成本 = 一次 val 全集生成 (~394 次 B 调用/skill), 可接受 (当前只跑 S₀-fail ~100, 多 ~3x; 仍远小于 test 2765)。

### 4.3 净收益门控公式 (替代 `new_delta >= best_val_delta`)
```
net(S) = (# S₀-fail 题在 S 下 pass) − (# S₀-pass 题在 S 下 fail)   (在 val 有效集上, 双侧 pass_rate>=0)
accept = net(S_new) > net(S_best)        # 严格净改进才换 best
```
- 比较 **net**而非 **rescue**: 一个 rescue +5 / regression -6 的 S_new 会被拒绝;
- **保留救回能力**: net 仍以 rescue 为主项, 只要回归不超过救回即接受, 不做"回归必须为 0"的硬门;
- tie 时 (net 相等) 可按 `net(S_new) > 0 and len(S_new) ≤ len(S_best)`(偏好更短 skill) 破平。

### 4.4 分层观测 (不强加门, 只记录/告警)
- 按 difficulty (easy/medium/hard) 拆 net, 写入 log;
- 若 **hard 层 net 为正但 easy 层 net 显著为负** → 打印告警 + 写入 issue, 供人判断; **不自动拒绝**(避免过度门控)。
- 任务分层只作**观测/归因**, 不入门控判据, 以保救回能力。

### 4.5 不做的事 (遵守"不过度设计")
- ❌ 不加逐轮 bootstrap CI 硬门 (val n=394 CI 宽, 会误杀);
- ❌ 不加"回归必须 = 0"的硬约束;
- ❌ 不引入多 arm 多重检验校正 (单门控无需)。

---

## 5. 是否需要额外 API 评测?

- **当前 Iter3 (PID 35094) 无需改**: 数据契约修复属于下一版本, 不重启、不影响 Iter3。
- **下一版本落地前, 若要离线复盘 iter1/iter2 的真实净收益**, 需要补:
  - 对 **S₀, skill_iter1, skill_iter2** 三个 skill, 各自在 **val 全集 394 题**上跑一次候选 B 生成 + 评测;
  - 量级 ≈ **3 × 394 ≈ 1200 次 B 生成 + 评测**(纯 val, 不碰 test)。
  - 其中 S₀/S₀-pass 题结果部分可从 `pro_val_s0_cache.json` 复用 (390 有效题), 因此**真正新增的是 iter1/iter2 在 390 题上的候选评测 ≈ 2 × 390 ≈ 780 次**。
  - **是否补**取决于是否需要用真实净收益数字来验证新门控公式; 若下一版本直接就改代码信任公式, 可**先不补**, 让新版本首轮即产出逐题落盘, 自然回填该数据。
- **建议**: 优先做 §4.1 (零 API 契约修复) + §4.2 (逐题落盘), 新版本首轮即获得完整净收益数据; §5 的 780 次补充评测**可选**, 仅在需要回溯比对 iter1/iter2 真实净收益时再做。

---

## 6. 一句话结论
现行门控是纯 rescue、对回归盲, 且失败池把 14 条 TestFormatError 基建题以 `-3.0→+3/+4` 假奖励喂进训练; 历史产物无逐题候选结果, **无法离线重建净收益**。最小修复: (a) 失败池加 `pass_rate>=0` 过滤; (b) 逐题候选落盘; (c) 门控改用 `net = rescue − regression` 在 val 全集比较, 分层只观测不设硬门。补充评测 ~780 次可选, 不阻塞下一版本。
