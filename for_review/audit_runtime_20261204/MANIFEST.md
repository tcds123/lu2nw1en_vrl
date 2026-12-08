# 运行时归档清单 — Pro Evolver (PID 35094) @ 2026-12-04

指令 P0-1: 归档历史及**当前实际运行**版本的源码/配置/初始与最终 Skill 及 SHA256，**区分历史版与新版，不用仓库当前文件冒充运行时版本**。

## 运行时身份
- 进程: `python -u scripts/xmodel_evolver_pro_launch.py --train-n 70 --iters 3 --g 4` (PID 35094, 2026-12-03 启动)
- 输出目录: `outputs/rq3/xmodel_evolver_pro_20261203/run_20261203_141709/`

## 运行时源码 (与 PID 实际加载一致)
| 文件 | SHA256 | 备注 |
|------|--------|------|
| `tf_skill_optimizer_appsplus.py` | `8b6023fc16bd9957765a6ef030f5252d92b2575f518d090744e39f139731cb2b` | **== 运行时磁盘文件 == git HEAD `ed9b2e4`（git status 干净, diff HEAD 为空）** |
| `appsplus_eval_v2.py` | `6c3e5744…99b1650` | evaluator v2 |
| `appsplus_eval_runner.py` | `87a702cf…61597a9f4` | 统一评测层 |
| `appsplus_contract_oracle.py` | `6f738b24…f3c5225fe04a2d38a` | 契约 oracle |
| `xmodel_evolver_pro_launch.py` | `97f78e81c8642d8dffec858a1df63fdab3a4dc1592670ef9d458b422fd9dcb4a` | 启动器 |
| `models_aimp.local.redacted.yaml` | `44420b1f…41ccb619f59` | 配置, **api_key→`<REDACTED>`** (已核实无长 token 泄漏) |

## 初始 & 中间 Skill (运行时实盘产物, 非仓库样本)
| 文件 | SHA256 | 来源 / 性质 |
|------|--------|------------|
| `S0_initial.md` | `40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2` | S₀ 初始 skill (1796 chars), 历史基线 |
| `skill_iter1.md` | `f7afcb54886fe6c82779d6766a1fec3fbb60f901ab8e1d0aec0cceb654652254` | Iter1 产物 (3874 chars); **当前 best_S** (val delta +0.0771) |
| `skill_iter2.md` | `dd1d036e7e70bedbb2cdc8d298bf3a5b3a77ba05a26298465d8c8e4c17e01365` | Iter2 产物 (3142 chars); **KEEP PREV 未采纳** (delta +0.0651 < +0.0771) |
| `experience_iter1.md` | `81083f31b129a598387779757c3f3c5cf94009733f25ad990df9318bd71ab2e8` | Iter1 蒸馏经验 |
| `experience_iter2.md` | `266d7b61a20c02f3a5844aaa7681b885ba94071b66792790e93eb952afc0428f` | Iter2 蒸馏经验 |

## 历史版 vs 新版区分
- **无历史版本差异**: 运行时 `tf_skill_optimizer_appsplus.py` 与其 git HEAD 逐字节相同、归档副本逐字节相同 → 当前运行的就是仓库主分支代码，**不存在"历史版被新版覆盖"的情况**。
- `skill_iterN.md` / `experience_iterN.md` 是运行时逐轮写入的**实盘快照**（iter 完成时落盘），不是仓库里的样本文件。`skill_iter3.md` / `tf_global_skill.md` 将在 Iter3 (末轮) 完成生命周期后补入本目录。

## A.2/A.3 核实产物 (0 API)
- 离线断言脚本: `scripts/audit_runtime_a2_a3_offline.py` (11/11 PASS, 逐字复刻运行时函数)
- 源码级结论: `docs/a2_a3_source_verdict_20261204.md`

## 补录 (Iter3 完成后 — 2026-12-05 01:10 完成)
- [x] `skill_iter3.md` + SHA256 — `d9185573ca98a925302f15f7c5ed5f812f56d1aee7e009632f7eaf446526036d` (2990 chars)
- [x] `tf_global_skill.md` (最终冻结 best = Iter1, 来自 run_dir) + SHA256 — `f7afcb54886fe6c82779d6766a1fec3fbb60f901ab8e1d0aec0cceb654652254` (3874 chars; cmp == skill_iter1.md IDENTICAL)
- [x] `experience_iter3.md` + SHA256 — `882f75e9774f66fe4638af6c14696122b99332013be03bf8d88dc672c6e5400c`
- [x] Iter3 门控结果追加到 `memory/xmodel-pro-runs-launched-20261203.md` — Iter3 `val routed delta=+0.0530 vs best +0.0771 (pass=0.8423) → KEEP PREV`; 三轮 best = Iter1 (3874 chars)。注: routed delta 为 rescue-only Oracle 上界, 不作独立部署净收益 (用户裁决)。进程末尾 `[#48] ABORT: test S₀ cache 缺 2765 题 (#123 守卫)` 为设计内防御, 非异常。

## Iter3 进度快照 (2026-12-04 17:00, 等待中, 不干预)
- 状态: **Iter 3/3 进行中, interview 阶段 [22/70]** (iter1/iter2 均已完成 70/70)。
- Iter1: delta +0.0771 **ACCEPT** (best); Iter2: +0.0651 **KEEP PREV**。Iter3 末轮最终门控结果待落盘。
- log `_logs/pro_evolver.log` 16:39 后 19min 无新行: **单题 API 慢, chat_target 内部 retries=5/timeout=300s 静默重试**, 主线程 futex_wait (as_completed 阻塞等 API), 套接字 ESTABLISHED → **未卡死, 不杀**。预计还需 ~1~4h 完成剩余 48 题 + 末轮门控 (全 val ~390 次, 单题曾出现 19min 长尾)。
- 运行隔离机制 (2026-12-04 更正, 见 issues #181 补记): PID 35094 由 `scripts/xmodel_evolver_pro_launch.py` **`runpy.run_path`** 一次性把整份源码编译进进程内存 (`/proc/35094/maps` 无 appsplus, `/proc/35094/fd` 无打开的 .py) → 进程启动后**不再重读磁盘**的 `tf_skill_optimizer_appsplus.py`。故工作树从 `8b6023fc…` (启动时) 改为 `ded664a0…` (net_gate WIP) 后, **进程内已加载字节 = `8b6023fc…` 原版, 对 Iter3 零影响**。⚠️ 早先写的「进程实际打开归档文件」不准确: 它打开的是工作树文件, 只是在 14:24 启动瞬间编译入内存后即与磁盘脱钩 (该文件内容当时逐字 == `8b6023fc…`)。
- 冻结清单见上「补录」; 完成即勾选并补 SHA。
