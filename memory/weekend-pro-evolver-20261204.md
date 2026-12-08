# 周末连续执行 — Pro Evolver 进度账本 (2026-12-04 起)

> 自主推进模式账本。每完成一阶段自动更新。进程/机器重启后从本文件 + `outputs/rq3/xmodel_evolver_pro_20261203/` 恢复。
> 硬约束: 不覆盖历史 Skill/结果; 不用 Test 选候选; 不缩减 iter/train_n/candidate; 不擅增预算; 遇预算不足/数据损坏/口径冲突 → 暂停并记录。

## 预算判定 (启动 net_gate 前, 已核对)
- `docs/next_round_api_budget.md` §S2: 「不显著永不构成否决」。旧 run iter1 +0.0771 ACCEPT / iter2 +0.0651 KEEP PREV = **正信号, 非不显著**。
- 用户当前消息**显式授权**「使用 --net_gate 1 推进下一版 Pro Evolver」→ 预算授权成立。
- net_gate 增量 = 门控 96→390/轮, val 有效 390 题 (pass294+fail96, infra4 排除)。train 侧不变 (复用 train_s0_cache.json, 过滤在内存)。
- **Test (2765) 不在本次授权范围内**(贵, 须 Skill 冻结+单独批准)→ 本轮新 run 用 `--skip_test 1`, 仅训练+gating+逐题落盘; Test 留冻结后单独确认。
- **路径 B**(新 run, 体现修复) 而非 A 回放。iter/train_n/g 保持 70/3/4 + covering=1。

## 阶段状态
- [x] 阶段0 预检: Mock 44/44 PASS; 解析器已验证; 断点/恢复能力已核实; launcher passthrough 可传 --net_gate/--out_dir/--skip_test。
- [ ] 阶段1 等 PID 35094 Iter3 正常结束 → 冻结 (skill_iter3/experience_iter3/tf_global_skill + SHA, 门控结果入 memory/MANIFEST)。**不干预进程**。
- [ ] 阶段2 实现 `--skip_test` (gating-only) 开关 (默认 0=全行为不变; 1=跳过 test 块, 省 2765×2)。
- [ ] 阶段3 启 net_gate run: 需 pid35094 释放; 优雅等待其退出后 launch (新 OUT: xmodel_evolver_pro_netgate_20261204, 旧 run 不动)。
- [ ] 阶段4 监控 net_gate run (自动重试/断点/磁盘/限流), 完成冻结 + 逐题复算 net。
- [ ] 阶段5 周末总结 (完成情况/结果/API 消耗/异常/冻结路径/下一步)。

## 断点 / 恢复 runbook (机器重启后)
1. `ps -p <PID>` 看 net_gate 进程是否活; 看 `_logs/` 最后 `[N/70]` 与是否落 `iter` 门控行 / `tf_global_skill.md`。
   - **注意**: evolver **无中途 iters 断点**(无 resume 标志); 中断只能**整轮重跑**。S₀ cache 是**文件缓存**, 重启不重烧 S₀ 调用。
   - skill_iter{t}.md / experience_iter{t}.md 是**门控后逐轮写**(L1550-1552);中途崩溃丢的只是还没写完的那一轮快照。
2. 若单轮某题异常 → `run_one` 内部兜底 agent_ok=False + eval_net 重试, **不会终止整轮**(已在 #181 验证)。
3. 重启用 launcher 同参数 (`--train-n 70 --iters 3 --g 4 --net_gate 1 --skip_test 1 --out_dir <NEW_OUT>`); 新 run_<ts> 子目录, 不覆盖旧。
4. API key 仅经 `configs/models_aimp.local.yaml`→env; 不打印/落盘/提交。

## API 实际消耗记账
- 旧 run (PID 35094, net_gate=0): iter1/iter2 已完, iter3 进行中 — 完成时从日志/产物核。
- 新 run (net_gate=1): 预计 interview 840 + gating 1170 + (Test 跳过) ≈ 2010 调用; 实际以日志 `[N/70]` × g 与 net_val_iter*.jsonl 行数核。
