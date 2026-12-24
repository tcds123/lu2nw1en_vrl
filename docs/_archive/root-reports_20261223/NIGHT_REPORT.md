# APPS-Plus 非空 S₀ 夜间实验报告

队列状态：handoff｜2026-12-23T03:17:37+08:00
依赖/下一项：G1/A；阻塞/说明：no verified resources before cutoff

Train 开发评估，不是历来未见。未读取 Test，Val64 继续封存。区间条件于已生成技能，不代表跨训练稳定性。

## 空初始化 pilot（仅探索）

完成臂：A_skillopt_full_contract, B_minimal_evolver, C_appsplus_original_core；账本状态：`{'A_skillopt_full_contract': {'receipt': 48}, 'B_minimal_evolver': {'receipt': 34}, 'C_appsplus_original_core': {'receipt': 69}, 'development': {'receipt': 192}}`。

旧独立开发：各臂通过次数 `{'fixed_empty': 16, 'fixed_initial': 16, 'historical_step15': 17, 'A_skillopt_full_contract': 15, 'B_minimal_evolver': 16, 'C_appsplus_original_core': 14}`。按原协议分开统计，不与非空结果混用。

## 完整组等权汇总

**非空主线未发出请求。** 三组各 100 题已冻结，两套离线验收通过；实际启动 G1/G2/G3：0/3，优化/终评/H：0/0/0 请求、0 实耗及预留、0 未决。既有 Stage 5 GLM 进程在交接核验时仍存在，共享余量未能核实；进程数不代表在途数。03:13:30 停止新开组的窗口已过，等待循环于 03:17:37 正常结束。退出码 0 表示正常交接，不是实验完成；没有非空结果、H 结果或算法排名。

## 交接

- 已核对的状态、最近记录和下一项：`/data/zhuldz/lunwen/outputs/skill_nonempty_night_20261222_v2/status.json`。
- 冻结清单：`/data/zhuldz/lunwen/outputs/skill_nonempty_night_20261222_v2/manifest.json`。未决 reservation 只隔离，不自动重发。
- 本轮命令（供复核）：`PYTHONPATH=/data/zhuldz/lunwen lunwen/bin/python -u scripts/skill_nonempty_night.py --execute`。**原入口固定截止时间已过，原样运行不会启动 G1。** 如另行启用新窗口，先核实共享余量与有效授权；新运行身份和时间窗需单独冻结，可核验复用这三组题单和协议，不改本轮清单、状态或旧账。未决槽：无。
- 改进优先项：若无成对 H 证据，不推广多来源合并；先用真实合并来源、合法候选和开发回退定位收益损失的环节。
