# GLM 门控因果实验 — 预算与执行闸门 (裁决 12-09 第3条)

> 状态: **提案 / 未启动任何 API**。等用户显式 go。本文件把"复用到什么粒度、要花多少、哪些闸门先过"钉死，避免边跑边改口径。

## 1. 0-API 揭露的方法学缺口 (运行前必须承认)

net run `run_20261207_012501` 的逐题 jsonl (`net_val_iter{t}.jsonl`) 只含 **val** 题，**不含 train forward 的 skill 变体文本**。因此"routed/soft 臂共享同一 forward 候选"这一前提**无法从盘上证实**，只能**机械复刻** (#197): 同 S₀、同 split、同 covering 切题 (Random(42+7919) 排序+游标)、同 g=4 温度 [0.7,0.8,0.9,0.7]。compose 温度 0.3 非确定 → 即使输入全同，S_new 文本也不逐字节可复现。

由此 **共享各臂只是"forward 机制相同 + val 评测复用同一 130 条 S₀-fail 缓存结果"**，不是逐字节同一候选。报告必须写明。

### 由 jsonl 得到的硬事实 (0-API)
| iter | S₀-fail (130) | 其中候选改变了 | 其中翻 pass | S₀-pass (207) 回归 | net |
|---|---|---|---|---|---|
| 1 | 130 | 60 | **33** | 40 | −7 |
| 2 | 130 | 69 | 38 | 39 | −1 |
| 3 | 130 | 63 | 34 | 34 | 0 |

- **"routed 从 iter1 起、soft 从 iter2 起才分叉" 只在撤离点比较 (vs S₀) 下成立。** 一旦 soft 在 iter2 晋升，iter3 下 soft 的当前基线 = S_new(iter2) 而非 S₀，三门**在 iter3 各自评估不同 skill 文本**。
- routed 的 `keep_better(S₀,cand)` 对 **60/69/63 道"候选改变结果"的 S₀-fail 题 ≠ 单纯跑候选** (keep_better 可保留 S₀ 的更高 soft)。所以能省的**只有 70/130 道"候选结果没变"的题**，不是全部。
  → routed 臂 val 评测的**真实成本** ≈ 3 × 60 ≈ 180 调用，而非最初假设的 ~0。

## 2. 两条执行线 (推荐 B)

### A. 纯重放线 (0 新 forward)
直接复用 net run 的 `skill_iter{t}.md` 作为每轮候选 → 只需组合 `eval_on_routed`(S₀-fail 子集) 与 `eval_net`(已有) 得到三口径。
- **优点**: 便宜 (~1100–1300 调用)，候选**完全由盘上给出**，无 forward 复现争议 (#197 不适用)。
- **缺点**: 三门在每轮评估**同一个** S_new → 展示"同候选下三门判定不同"，但**不含各门自己的搜索轨迹** (真实晋升会改变下一轮的 compose 基点)。裁决要求"仅在真实决策分歧后开展独立轨迹"，这一线**到不了**。

### B. 独立轨迹线 (推荐; 裁决字面要求)
共享 forward、仅在真实分歧后开轨迹:
- **每个 train 题 forward (g=4 B-eval + distill + compose 输入) 只跑一次**，落 per-item 缓存，两臂共用 → 省一半 forward。
- **val 评测按臂各跑** (routed 的 keep_better 要候选文本原样, net 的 jsonl 只存结果)。
- iter t 的 compose 基点 = 该臂"已接受"的 skill → 分歧后轨迹自然分叉。

## 3. 预算 (GLM, per-item 缓存 + 两臂交错)

### 调用数
| 项 | 计算 | 调用 |
|---|---|---|
| forward (共享, 每轮 ×2 arm × 独立性) | iter1 全新: 70×(4+1+1)+1 = 421；iter2/3 与 iter1 各重叠 ~40 题 (covering 7 重叠 20 题/轮) → 各 ~70×6 − 40×6 ≈ 180 (若缓存命中)；保守按 70×6 = 420 计 | 首轮 421 + 2×~250 (含命中失效) ≈ 920 → **保守 1260** |
| routed val 评测 | 3 轮 × (≈60 变化的 S₀-fail + 少量重试) ≈ 180 | 180 |
| net val 评测 (含 regression 观测, 全 337 有效) | 3 × 337 = 1011 | 1011 |
| merge + compose | 3×2 arm × 2 = 12 | 12 |
| **合计** | | **≈ 2460 (保守下界) ~ 2700** |

> 注: forward 的 g 变体并行 (rewriter_parallel) 会让实际 wall 更短，但**调用数不变**。

### Tokens (GLM-5.2, per-API-call 估算)
| 阶段 | 输入 tok/call | 输出 tok/call |
|---|---|---|
| tf_rewriter (S₀ + 题面 + test_code + 经验池 + hint) | ~3.0k | ~2.5k (max 4096) |
| tf_distill (4 rollout 摘要 + 题面) | ~2.5k | ~1.0k (max 1500) |
| tf_merge (70 经验 + 当前池) | ~6k | ~1.5k (max 2000) |
| tf_compose (S₀+经验池) | ~5k | ~2.5k (max 4096) |
| val eval (system=skill + question) | ~1.5k | ~1.2k |

- forward 1260 × ~3.1k ≈ 3.9M
- val 1191 × ~2.7k ≈ 3.2M
- merge/compose 12 × ~7k ≈ 0.1M
- **合计 ≈ 7–9M tokens (GLM)**；比 12-09 指令所述 20–24M 低一半，因为本设计做了 per-item forward 缓存 (原估按两臂各跑全 forward 计)。

### Wall-clock
- 单链路 48min ≈ 1300 请求 (≈0.45 RPS, LiveMath 实测)。若两臂交错 (每 arm 1 worker, g 内 rewriter 并行) 但**共享单一 endpoint 队列**，有效仍 ~0.45 RPS (链路争用)。
- 用户指令要求"既有费用授权内自主推进"; **问句**: 是否允许与其他实验 (如 Pro S₀ 控制 92714) **并发占用同一 aimpapi**，还是串行排队? 串行则预计 ~1.5×2 = **3–4h @ 单链路**。

## 3b. 实际预算更正 (裁决 12-09 第4条: 更新实际预算)

- **Test 不重跑**: GLM Test S₀ (`outputs/rq3/glm-5.2/rq3_test_20261207/test_s0_cache.json`, 2765 有效) 与 SkillOpt test cache 均**已存在**, 冻结候选后复用 (裁决第2条) → 原"≈2765 test calls"**不计入**。
- **各臂进化 (search 阶段)**: soft + routed 两臂串行, 每臂 3 iters, ~1470 calls/臂 (`iters*train_n*(g+2)+iters`, train_n≈70, g=4) → **≈ 2940 calls**, 各在自身 `budget_start.json` 记录 est, 实际跑完回填 `budget_end`。
- **A_net**: 复用历史 net run (`xmodel_evolver_glm_netgate_20261206/run_20261207_012501`), 先做冻结候选一致性核 (`_frozen_candidate_check`), 0 新调用。
- **soft★**: 离线由 A_net per-item 计算 (无符号 `mean max(0,c-s0)` + **有符号** `mean(c-s0)` over S₀-fail), 不参与晋升, 0 新调用。
- **Test (freeze 后)**: 复用既有 cache `_val_key` 命中部分; 仅对最终 Skill 配置未命中题补跑 (预计远小于 2765)。
- 串行: 等 Pro S₀ control PID 92714 (`--splits val,test`) 退出后再启动, 避免网关切竞争。

## 4. 启动闸门 (全部通过才发 API)

1. **一致性修复 — ✅ 已执行 (3 compose 抽样, ~3 calls)**: `--consistency` 改用 `E.extract_experiences` 后的经验核，并把逐字串相似度换成 **topic 粒度余弦** (compose 温度 0.3 改写句子致逐字串失配)。最终判定 `topic_cos new→pool=0.50 ≥ ref→pool=0.417 → forward_input_structural_ok__compose_stochastic`。**局限**: per-item forward 产物 (rollout+distill) 盘上不存在，输入一致性只能从下游 compose 重建做**间接**检验; 结论为"不矛盾于同输入"，非逐字节证明 (#197)。耗 3 次 compose 调用 (<预算).
2. **切题池核对 — ✅ (0 API)**: train S₀-fail 池 326 题, iter1 取 70 (确定性 `Random(42+7919)`); train/val id 交集 **0** (split 隔离成立), 覆盖池与 net run val 130 题不使用同题 → 选 70 题与 forward 判据不重叠。**原"≥60 交集"判据本身口径错误** (train 题不应出现在 val S₀-fail 集); 正确判据是隔离=0, 已满足。
3. **缓存/续跑 — ✅ 已实现**: `_run_arm` 加 `exp_cache_{arm}.json` (键 `arm/t/qid/md5(exp_pool)`, 池变化即 miss) + `val_cache_{arm}.json` (键 `md5(skill)`)。断点/重跑不重烧; 交叉臂在共同前缀上自然共享 val 缓存 (同 skill 文本)。**dry 已验证**。
4. **stall 闸**: ≥30min 无进度写盘 → kill; 记录 Issue。**启动时执行**。

## 5. 门控口径 (固化，不再改)
- **A_net**: `net = rescue − regression` over val 全 337 有效题; accept iff `net > 0` 或 (`net==0` 且 `len(S_new) < best_len`)。
- **A_routed**: 仅 S₀-fail 130 题 (按 val S₀ cache hard==0) 跑 `run_one(S_new)`; `keep_better(S₀,cand)`; 全 val delta = `mean(routed − s0)`; **routed_delta = mean over S₀-fail** vs S₀ pass 均值; accept iff `routed_delta > 0` (即 Δ vs 当前接受 best)。
- **A_soft**: `soft_net = mean over 337 有效题 (cand − s0)`, numeric (不用 `_state` 阈值); accept iff `soft_net > soft_net_best`。
- **三门 val 评测缓存源**: 共用同一 `s0_cache_val_d5.json` (394 题, hard=207)。**不依赖 net run 的 val 结果做 forward 候选**。

## 6. 期望结论方向 (可反直觉; 不为某门控选择性报告)
- routed 在 iter1 接受 → iter1 的 S_new 成为 iter2 的 compose 基点；net 两轮拒绝，基点仍为 S₀。
- 若 routed 轨迹最终 skill 在**完整 net** 上不优于 S₀，则"routed 形式类似 net 但晋升弱候选"成立 → 推翻"换门控无差异"的旧口径。
- 若两轨迹最终 skill 在完整 net 上不可区分 (CI 跨 0)，则"evaluation variance 吃掉了 gate 收益"成立 → 需要在 k 上放大。
- **任一结论都接受**；不据"预期方向"裁剪中间结果。

## 7. 落地改动草案 (未执行)
- `scripts/xmodel_glm_arm_traj.py` 加:
  - `--cache_dir`: forward 缓存目录 (per `{t}_{qid}.json`)。
  - `--parallel routed,soft`: 两臂 ThreadPoolExecutor 交错 (每 arm 1 worker, g 内串行或 rewriter_parallel)。
  - `--skill_override`: 从盘读 skill 文件，跳过 forward 仅跑 val (纯重放线 A 用)。
  - `--soft-support routed`: 新增 soft★ 回放 (soft_net 仅 S₀-fail 子集, 用 routed keep_better 的结构), 与 soft 全量对照。
  - `--regen-consistency`: 用 `extract_experiences` 修一致性判定 (1 call)。
- **不触碰** `tf_skill_optimizer_appsplus.py` 引擎本体; 一律在 `xmodel_glm_arm_traj.py` 包装层加。

## 8. S₀ 基线 (新增; Issue #202)
Pro 控制 S₀ 今日新采 val 与正式基座逐题 hard 翻转 **46/380 (12.1%, 双方均合法题上)** → **单次 S₀ 采样不可作 gate 基座**。⚠️ 更正: 46 是**逐题硬状态翻转率**(不是 net 收益 ±12 题; routed 集合 base↔control 仅 Jaccard 0.55)。详见 Issue #202 更正与 `scripts/xmodel_s0_flip_and_routed_sensitivity.py`。

- **GLM 门控因果**: 已验证 `s0_cache_val_d5.json` 即 net run 20261207_012501 的**同一批** S₀ 结果 → 三臂共用**同一份** cache 即满足同批对齐, **不另采 S₀**。
- **A_soft 数值**在跨批 S₀ 下浮动 ±0.01 量级; 本实验同批, 不受该漂移影响。
- 与 #202 的 Pro 情况不同: GLM 的 val S₀ cache 就是 net run 用的同一批 (0-API 核实)。

## 9. 决定清单 (等用户确认)
1. 选 **A (纯重放, ~1200 calls / 复用盘上 skill)** 还是 **B (独立轨迹, ~2500 calls)**?
2. 是否允许与其他 GLM/Pro 实验**并发占 aimpapi**? 串行则 3–4h。
3. 是否加入 **soft★ (S₀-fail 支撑的 soft) 回放**?

> 默认建议: **B + 串行 + 加 soft★**。理由: A 到不了裁决要的"独立轨迹"; 串行单链路才不污染 stall/限流观测; soft★ 直接检验 "routed≈net 等价" 的代数分解。
