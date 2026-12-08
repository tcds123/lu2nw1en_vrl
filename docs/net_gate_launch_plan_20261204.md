# P1-6 下一版 Evolver 启用 `--net_gate 1` 启动方案 + API 预算 (2026-12-04)

> 状态: **待用户确认**。本文不启动任何 API; 当前 PID 35094 (Iter3) 不受影响 (运行的是归档 SHA `8b6023fc…` 原版, 见 `for_review/audit_runtime_20261204/MANIFEST.md`)。工作树 `tf_skill_optimizer_appsplus.py` 已是 `--net_gate` 版 (SHA `ded664a0…`, 默认 0=旧路径逐字保留, mock 44/44)。

## 1. 改了什么 (相对当前运行版)

| 维度 | 当前运行版 (`8b6023fc`, net_gate=0) | 启用 `--net_gate 1` |
|------|----------------------------------------|----------------------|
| 训练失败池 | `hard==0` 即入池 (**含 14 条 TestFormatError `agent_ok=True,pass=-3.0` 假失败**) | `agent_ok==True & pass_rate>=0 & hard==0` 去重 → **剔 infra/哨兵** |
| 门控目标 | `eval_on_routed`: 只对 **S₀-fail (96 题)** 评候选, **S₀-pass 66% 回归盲** | `eval_net`: 对 **全部 S₀ 有效题 (390 题)** 评候选, net=rescue−regress |
| 晋升判据 | `new_delta >= best_val_delta` (纯 rescue 上界) | `net > best_net`, 平 net 偏好 **更短 Skill** |
| infra 边界 (#181) | 候选崩/eval 错 → 可能缩集合虚增 net | 重试后仍崩 → S₀-pass 计 regress / S₀-fail 不给救援; **仅 S₀-infra 排除**, `net==net_strict` 无后门 |
| 落盘 | 无逐题候选 | `net_val_iter{t}.jsonl`(每轮含被拒) + `net_val_best.jsonl`, 字段齐 → 可离线复算独立部署净收益 |

## 2. API 预算 (基于实盘 cache 计数)

实盘分布 (`run_20261203_141709/s0_cache_val_d5.json`, 394 行):

```
val  S₀: pass=294, fail=96, infra=4   (有效 390, 排除 4 sentinel)
train S₀: fail=170, pass=593, infra=14 (777 行; infra 全部是 TestFormatError)
```

每轮 API 消耗 (train_n=70, g=4, iters=3):

| 阶段 | 调用次数 | 说明 |
|------|---------|------|
| interview (per iter) | 70×4 = **280** | `rollout_group` 每题 g=4 变体生成 (含重写器 + B-eval delta) |
| **门控 旧** (per iter) | 96 | 只评 S₀-fail |
| **门控 新** (per iter) | **390** | 评全部 S₀ 有效题 (≈4.1×) |

整轮对比 (iters=3):

| 项 | 旧 | 新 | Δ |
|----|----|----|---|
| 门控合计 | 288 | **1170** | **+882** |
| interview 合计 | 840 | 840 | 0 |
| 训练侧合计 | 1128 | **2010** | **+882 (+78%)** |
| 末轮独立 Test (`eval_independent`, 2765 题) | 2765 | 2765 | 0 (不变) |
| **总计** | 3893 | **4775** | **+882 (+23%)** |

**结论**: 启用 net_gate 的增量成本 ≈ **+882 次调用/轮 (~+23% 总预算, +78% 训练侧)**。门控本身约翻 4×, 但 interview 已是最大头, 故总增幅可控。

> 注: interview 内部 rollout_group 的 g=4 含重写器与 B-eval, 实际 token 大于纯 chat; 门控 eval_net 单次是一次 chat+eval。上表为**调用次数**预算, token 预算需按 tokenizer 实测 (当前无 per-call token 落盘, 建议本轮新增记账)。

## 3. 两条执行路径 (二选一)

### 路径 A — 离线回放复评 (0 新生成, 省 interview)
用已冻结的 iter1/iter2/iter3 候选 Skill, 在 val 全 390 题上各跑一次 `eval_net` 补评, 直接比较新旧门控对「已发生候选」的接受/拒绝是否不同。
- 成本: 3 候选 × 390 = **1170 次** (仅门控, 无 interview)。若只回放 iter2 (被旧门控 KEEP PREV 的那个) → **390 次**。
- 价值: 验证「旧门控漏掉的回归是否会让 iter2 实际更差」, 不改训练。
- 局限: 不改失败池、不再训练; 只能诊断, 不能产出新 Skill。

### 路径 B — 新一轮全量启用 (推荐, 体现修复)
```
cd /data/zhuldz/lunwen
python -u scripts/xmodel_evolver_pro_launch.py \
    --train-n 70 --iters 3 --g 4 --net_gate 1
```
(从项目根运行, launcher 注入 route/key 后 `runpy.run_path` 执行 evolver → 新 run_dir; 旧 run_20261203_141709 **保留不动**)
> ⚠️ 需先确认 launcher 已把 `--net_gate 1` 透传给 evolver (extras 原样前进); 否则先补 launcher argparse 透传 (见 §6 预检)。
- 成本: ~4775 次 (见上表)。
- 价值: 干净失败池 + 净收益门控 + 逐题落盘, 产出可与旧 run 配对对照。
- 预检: 先在 **mocked / 小 train_n (如 5)** dry-run 验证 `--net_gate 1` 端到端落盘 (net_val_iter1.jsonl 出现、被拒候选也在), 再全量。
- ⚠️ **launcher `OUT` 硬编码** (`scripts/xmodel_evolver_pro_launch.py:27` = `.../xmodel_evolver_pro_20261203`), 路径 B 默认会**写进已冻结的旧 run_dir**。evolver 自身**支持** `--out_dir` (L1309 `ap.add_argument("--out_dir", default=OUT_DIR)`; run_dir = `os.path.join(args.out_dir, f"run_{ts}")`), 经 launcher `parse_known_args` passthrough 可透传 → **执行时加 `--out_dir outputs/rq3/xmodel_evolver_pro_netgate_2026XXXX` 即可**, 旧 run 不动, 无需改 launcher。`--net_gate 1` 同样透传。

**建议**: 先 A 回放 iter2 (390 次) 拿到新门控对已有候选的判定, 再决定是否 B。两者都需用户批准启 API。

## 4. 待确认决策

1. 选 **A (回放 iter2, 390)**、**A 全部回放 (1170)** 还是 **B (新一轮 ~4775, 增量 +882)**?
2. 若 B: 沿用 `--train-n 70 --iters 3 --g 4` 还是放大 iters (每增 1 iter ≈ +670: 280 interview + 390 门控)?
3. 是否本轮新增 **per-call token 记账** (train 侧当前只有调用次数, 无 token), 以便下一版预算精确?

## 5. 安全 / 不变量
- 不触碰 PID 35094; 旧 run_dir 保留, 不覆盖 (如需改历史产物 → `_superseded/`)。
- API key 仅经 `configs/models_aimp.local.yaml` → env, 不打印/不落盘/不提交; 归档副本已 `<REDACTED>`。
- Test 仅在 Skill 冻结后跑 (路径 B 末轮 `eval_independent`), 不用 Test 选 Skill。
