# Run F 跨模型复现 — 启动配置与准备 (2026-12-10, 0 API)

> 目标: 验证同一套 Skill Evolver 能否在不同基础模型上, 各自从**原始 S₀**出发产生相对各自 S₀ 的正向提升。
> 不强制超 SkillOpt, 不追性能上限, 不要求每轮晋升。Test106 只在最终冻结后测, 不参与选择。
> 状态: **本次仅准备, 不启动真实 API**。

## 1. 版本冻结 (算法 = v2 原样 + Run F 持久化工程层)

| 层 | 内容 | 是否改变搜索行为 |
|---|---|---|
| **搜索算法** | Run E v2 commit `cabf910` (sha256 f3c49efb…), 冻结于 `rl/train/verl1/skill_evolution/runf_lib/` | — (就是产生 LEAF2 的机制) |
| **持久化工程层** | `evolution_tree.py` 旁路记录 + `run_f.py` Fork/Resume/Rollback/Unified-Select | ❌ 不改 (旁路 gate_trace.record, 不触碰搜索) |
| **并发 worker** | `TF_EVAL_WORKERS` (env, 默认 30; 按模型 RPM 再降) | ❌ 不改搜索, 只影响吞吐 |

### 1.1 v2 原样 vs Run F 精简版 的配置差异 (关键, 已核对 manifest + evolver_log.args)

| 参数 | v2 产生 LEAF2 (cabf910) | Run F 精简版 (已跑) | 跨模型采用 |
|---|---|---|---|
| n_parallel | 4 | 2 | **v2 原样=4** (经用户确认) |
| expand (+candidates=2) | ON | OFF | ON |
| overlay | ON (默认) | OFF | ON |
| crossover (2-parent) | ON (默认), xo_multiparent=0 | OFF | ON |
| dynamic_registry | ON | OFF | ON |
| facet_adaptive | ON | OFF | ON |
| merge_prune | ON | OFF | ON |
| rescue_on_reject / veto_upper_bound / veto_skip_n1 | ON | OFF | ON |
| facet_group_admit | ON | OFF | ON |
| subset_admit | ON (默认) | ON | ON |
| global_inherit / paired_rescore / pool_filter / bootstrap | ON | ON | ON |
| iters | 6 | 2 | **2** (用户指定) |
| K / eval_k / train_n / shuffle_seed | 4 / 3 / 18 / 0 | 同 | 同 |

> **重要**: 只有 n_parallel/iters/持久化层不同带来的差异需说明; 其余算子全部回到 v2 原样。
> 即"跨模型版本 = v2 完整搜索 + Run F 持久化树 + 2 轮 + n_parallel=4"。
> Run F 精简版与 v2 原样的差异**属于搜索行为变更**(关掉 6+ 算子), 因此跨模型**不用精简版**。

### 1.2 run_f.py 新增 `--v2-full` 开关 (已实现)
```bash
python run_f.py --fresh --v2-full --iters 2 --n_parallel 4 --eval_k 3 \
  --tree-root outputs/xmodel/evolution_tree --out_dir outputs/xmodel/<model>_s0 \
  [--s0_cache <model 自己的 S0 cache>]
```
- `--v2-full`: expand/overlay/crossover/dynamic_registry/facet_adaptive/merge_prune/rescue/veto/facet_group_admit 全开 (复现 LEAF2 机制)。
- 持久化树/Fork/Resume/Rollback/Unified-Select 始终启用。
- dry 校验: `python run_f.py --fresh --v2-full ... --help` 已过; 真实前再 dry。

## 2. 模型选择与调用配置

| 优先 | 模型 | 网关 base_url | 特殊处理 | RPM |
|---|---|---|---|---|
| 1 | **glm-5.2** | `https://aimpapi.midea.com/t-aigc/aimp-glm/v1` | **必须**: stream_patch + thinking-off patch (GLM 默认开思考会污染 eval); max_tokens 16384 | 8 |
| 2 | **deepseek-v4-pro** | (aimpapi pro 路由) | system-role 长流注入风险 (见 Issue #195/#196), 需流式 + 留意 | 按实测 |
| 0 (基线) | deepseek-v3.2 | aimpapi-deepseek | 已有 LEAF2/全部结果 | 28 |

关键约束 (用户):
- 每个模型**独立从原始 S₀ 出发**, 不用 LEAF2, 不继承其他模型策略/失败池。
- **s0_cache 必须每模型重算**: S0 pass 依赖模型, DeepSeek 的 cache 对 GLM/Pro 无效。evolver 在 cache manifest 不匹配时自动 precompute (n=71×k=3 ≈ 213 calls/model)。
- 并发 ≤30 且遵守各服务商 RPM: GLM RPM=8 (burst 1) → TF_EVAL_WORKERS 设 ≤8 更稳妥; Pro 按实测。
- 无累计调用硬上限; 保留预算账本 + 异常保护 (Run F 已加 budget_guard hard-stop + 原子写)。

## 3. 建议初始配置 (每模型)

| 项 | 值 |
|---|---|
| Dataset | LiveMathBench, select71 / test106 |
| 起点 | 原始 S₀ (`initial.md`, 每模型相同文本, 但 S0 cache 各自重算) |
| 轮次 | 2 |
| n_parallel | 4 (v2 原样) |
| eval_k | 3 |
| K / train_n | 4 / 18 |
| 搜索 | `--v2-full` (v2 完整机制) |
| 持久化 | Evolution Tree per model (`outputs/xmodel/evolution_tree_<model>/`), 统一选择集择优 |
| 选择 | 终局 select71 统一择优, **不用 test106** |
| 成本上限 | 无硬限; 预计每模型 ~13-20k calls (v2-full 多算子, 高于精简版) |

## 4. 实验目标与收尾标准

- **主目标**: 每个模型最终冻结 Skill 在其 test106 上相对**该模型 S₀** 的 Δ 是否为正 (点估计 + CI)。
- 不强制超 SkillOpt; 不要求每轮晋升。
- **最终 Skill 冻结后才能测 test106**; 选择只用 select71。
- 若某模型取得可信正向效果 → 及时收尾, 不反复调参。

## 5. 启动前 checklist (真实运行前逐项确认)
- [ ] `run_f.py --v2-full` dry 通过 (argv 正确, 模块 import OK, 树目录可写)
- [ ] GLM: stream patch + thinking-off patch 安装顺序正确 (thinking_off 必须在 stream 之上)
- [ ] 每模型 S0 cache: 首次运行现场重算, 并校验 manifest (k=3, seed=0, skill_hash=68571cb2a6)
- [ ] 并发: 设 `TF_EVAL_WORKERS` ≤ 模型 RPM
- [ ] 预算/异常: budget_guard ledger 路径每模型独立; hard-stop 阈值生效
- [ ] test106 隔离: 搜索/选择代码路径不读取 test106 (run_f 只传 select71; 终测单独脚本)

## 6. 本阶段不做的
- 不启动真实 API (用户要求: 准备完成后集中汇报一次)。
- 不新增算子, 不重设门控, 不做大规模审计。
- 不改 LEAF2/Run F 已冻结结果。

---

## 7. 准备完成状态 (2026-12-10)

- ✅ `run_f.py --v2-full` 实现+dry 通过: argv 与 `launch_livemath_runE_v32.sh` 的 v2 原样逐项一致 (仅 iters=2/out_dir 不同)。
- ✅ `scripts/runF_crossmodel_launch.sh` 就绪, glm-5.2 / deepseek-v4-pro 两模型 DRY 均通过 (n_args=34)。默认 DRY=1, 不触网。
- ✅ 每模型独立树 (`outputs/xmodel/evolution_tree_<model>`) + 独立 S0 cache (现场重算)。
- ✅ Run F 论文档案口径声明已补 (`paper_results/runF_evolution_tree/README.md` §2.5, 历史 test106 vs 本次 select71 严格区分)。
- ⏸ **未启动任何真实 API** (符合用户要求)。

### 真实启动 (待用户批准后)
```bash
DRY=0 bash scripts/runF_crossmodel_launch.sh glm-5.2
DRY=0 bash scripts/runF_crossmodel_launch.sh deepseek-v4-pro
```
启动后按 §5 checklist 核对首条日志 (模型名/base_url/workers), 运行中监控 API 错误率与进度; 两轮完成后用 `scripts/runF_select.py` 统一 select71 择优, 再单独 test106 终测。
