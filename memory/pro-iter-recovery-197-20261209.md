---
name: pro-iter-recovery-197-20261209
description: #197 Iter1/Iter2 旧评测无效 (600s 墙钟缺陷+基座污染), Iter3 候选选择受 resume 基点变化污染; 用原协议(cand_results=None)重做候选选择与重组; 快照迭代结果 | iter1 结果 net=−3; iter2 未跑
metadata:
  type: project
---

# Pro Evolver run_20261207_174036 迭代恢复 (#197) — 进行中

## 证据 (2026-12-09, 只读 + 0 新增评测)
- **旧 Iter1/Iter2 net 无效**: `_backup_.../run.log` 记 "⚠ 319 题触发墙钟超时 (_FUT_WALL=600.0s)" / 284 题; Iter1 212、Iter2 224 题 s0-pass 被记 regress_uncertain。
  **基座污染**: backup `s0_cache_val_d5.json` 390 题 **live** pass=311 (79.0%) — 与下面原版 Pro S₀ 缓存不同 → 旧 Iter1/Iter2 候选是相对一个非 Pro-S₀ 的缓存评测的。
- **Iter3 +4 候选选择被 resume 污染**: 12-09 实跑用 `pro_20261203/pro_val_s0_cache.json` (394 题 **Pro live**, pass=294, `evaluator_version=legacy` **非 D5**, D5 重建后 cache=394 pass=294 hard=294 = run.log 一致)。
  Resume 把 compose 基点改为 Iter2 S_new → Iter3 候选 = Iter2+经验3, 而非设计中的 S₀+经验3。直接重评 `skill_iter3.md` 是对 harvest-and-test 污染的 S_new 打分, **不能当独立验证**。
- **诚实正面结论**: Iter3 输出 skill (skill_iter3.md, 3525 chars) 在 run 所用缓存上 net=+4 (rescue 29 / regress 24 / infra 9, 其中 5 为 HTTP 500)。独立验证需新候选 (重组)、新缓存。

## 行动
1. `scripts/xmodel_pro_recovery_recompose.py` (原版协议: `eval_net(cand_results=None)` + 2400/2700s 墙钟)
   对 t=1,2: **现场** v1 `compose_global_skill(S₀, experience_iter{t})` 重合成候选 (= 与原轮同代码路径, 不改经验), 评测。
   **基座 = Pro S₀** `pro_20261203/pro_val_s0_cache.json` (394, live pass=294) → 引擎 `rebuild_fn_call_cache` D5 重建 (57 fn-call, hard 294→294)。
   落盘 `outputs/rq3/_recovery/pro_restart_174036_recompose/iter{t}/`。
   - 首启 (PID 79835) 误用 run 盘上 Tier-A 缓存 (pass 311, 实为 Flash 基座) → **14:0x 已停**, 日志存 `*.tierA_base_aborted.log`, iter1 产物删除; 以 Pro 基座重启 (PID 85776)。
   - 注意 (12-09 已核实): 启动行 `S0 pass=311/390` 的 311 = `sum(pass_rate)` 的浮点和 **310.83 四舍五入**, 不是门控 pass 数; 门控 pass (`_state(pass_rate>=1.0)`) = **294 / 390 有效 / 4 infra**。已核对 Pro raw 缓存与 run 盘 D5 缓存逐题 hard/pass_rate/response 完全一致, D5 rebuild 改动 0 题。详见报告 §3.7。
2. Iter2 salvage (`_salvage_iter2/`, 独立 Flash-100 缓存口径, 恒等复现落盘 skill_iter2) 已完成:
   n=99 (缓存仅 100 题), S₀ 65/99, net=−1 (rescue 10 / regress 11), net_matched 0。cv 预算丢失 (无响应), 只能作为**独立 cache 上的佐证**, n=99 功效不足, 不作判定。
3. 状态标签: 旧 3 轮 net **不作结论**; 结论窗口 = 重组合之后。

## 关联
- Issue #196 (注入时间边界, 协议可恢复); [[pro-skillopt-test-blocked-196-20261208]]
- 正式 Test 需 S 口径 (无 skill) 冻结缓存, 不能用 text-Tier-A val 缓存 freeze; 暂不启动。

## 结果 (12-09 完成)
- **iter1 重组候选** (2732c, 原落盘 3447c) 在 Pro S₀ (294/390) 上 **net=−3** (rescue 30 / regress 33)。历史 iter1 因 600s 墙钟 (271/390) 不可比。
- **iter2 未跑**: 脚本 L82 `src_cache` NameError 在 iter1 产物完整后、写 meta 时中断; 已修脚本 + 补写 meta, **未重启**(不增预算)。见 Issue #197c。
