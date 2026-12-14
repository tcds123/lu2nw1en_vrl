# Run F 使用说明 — Fork / Resume / Rollback / 历史择优

> 关联设计: `docs/runF_design_20261209.md`。基础搜索 = Run E v2 (`cabf910`)，冻结在 `rl/train/verl1/skill_evolution/runf_lib/`。
> 所有模式都在 `rl/train/verl1/skill_evolution/` 下执行，`source ../../../../lunwen/bin/activate`（或项目根 venv）。

## 0. 持久化 Evolution Tree

`--tree-root outputs/runF_evolution_tree/`（默认）。结构：
```
nodes/<node_id>.json     不可变节点 (血缘/证据/事件/预算)
blobs/<skill_hash>.md     Skill 全文 (按 hash 去重)
evolution_tree.jsonl     append-only 事件流
evolution_tree.mmd       Mermaid 可视化 (每次 run 结束刷新)
historic_l2_diagnostics.json  历史 test106 补评 (仅诊断, 不进选择)
```
- 文本相同 ⇒ 共享 blob，但仍建独立节点（不丢搜索历史）。
- 主树边 = 实际生成父本 (parent_id)；Global Inherit/多父 = extra_parent_ids。
- 原子写 (tmp+os.replace)；可长期持久化，不依赖 /tmp。

## 1. Fresh Start（从原始 S₀）
```bash
python run_f.py --fresh --branch-id fresh_A \
  --iters 2 --n_parallel 2 --eval_k 3 --max_calls 20000 \
  --out_dir outputs/runF/fresh_A
```

## 2. Fork from Node（从任意历史节点开始，不改 S₀）
```bash
# ref 可为: node_id (n00021_0c05cbd8a8) / skill:<hash> (skill:0c05cbd8a8) / node_id 前缀
python run_f.py --fork-from skill:0c05cbd8a8 --branch-id fork_leaf2 \
  --iters 2 --n_parallel 2 --eval_k 3 --max_calls 20000 \
  --out_dir outputs/runF/fork_leaf2
```
- 新 run_id/branch_id；起点全文 = 目标节点；新分支头节点挂到目标节点下（有历史来源）。
- facet 搜索状态按起点重建，不继承旧分数/门槛/缓存；原 S₀ 不变（仍为固定基线）。

## 3. Resume Run（同一次中断实验无损续跑）
- 引擎内 `--resume <prior_run_dir>`：恢复 best/leaf/archive、跳过 baseline 重测、从已完成轮次后继续；已完成有效候选的评估复用以避免重复扣费。
- 若旧产物无法完整恢复状态 → 明确**降级为 Fork/Warm Restart**（打印提示），不冒充无损续跑。
- 预算账本 `--resume` 时累计沿用（不清零）。

## 4. Rollback（历史最优保留与回退）
```python
from evolution_tree import EvolutionTree
et = EvolutionTree("outputs/runF_evolution_tree", run_id="rb", branch_id="rb_b1")
# 手动回退到某节点（保留全部历史，新建分支头，parent=目标）
r = et.rollback_to("n00021_0c05cbd8a8", new_branch_id="rb_from_leaf2")
# 回退到 best（best 必须由合法 select 集评价得出，非 test106）
r = et.rollback_to("best", new_branch_id="rb_best", best_node_id="<select选出的node>")
```
- rollback **只新增**分支头节点，不删除/不覆盖任何历史节点（V5 验收）。

## 5. 终局历史择优（不用 test106）
```bash
python scripts/runF_select.py --tree-root outputs/runF_evolution_tree --run-id runF_x \
  --candidates skill:68571cb2a6,skill:0c05cbd8a8,<last_global>,<global2>,<local1>,<local2> \
  --last-global <last_global> --eval_k 3 --out outputs/runF_select_x
```
- select71 重评 → 平均 Pass Rate 选 Best Checkpoint；平局优先 Last Global，再按输入顺序。
- 输出 `select_results.json` (`test106_used: false`)。

## 6. 验收 (0 API)
```bash
python rl/train/verl1/skill_evolution/test_runF_acceptance.py   # V1–V7 全 PASS
python scripts/runF_restore_history.py                          # 从 v2 产物恢复历史树
```

## 7. 差分输出 (Last Global vs Best Checkpoint)
- Last Global = 传统最终输出；Best Checkpoint = 历史择优。
- 二者不同 → 在 test106 上同批比较（含 S₀ + 起点）；相同 → 复用不重测。
- 分别报告新增进化成本、含历史训练的累计成本（LEAF2 历史搜索 + 补评 636 计入），不把 Warm Start 说成零成本。
