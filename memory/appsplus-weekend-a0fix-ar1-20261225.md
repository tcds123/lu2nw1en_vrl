---
name: appsplus-weekend-a0fix-ar1-20261225
description: APPS-Plus 周末自主实验 (2026-12-26/27) 启动 — P=A0fix R1, A0fix-AR1(诊断+修订), Gate337/Mini559/冻结/241/全量
metadata:
  type: project
---

# APPS-Plus 周末实验 A0fix-AR1 (T0 2026-12-25 18:17 CST; 截止 2026-12-27 10:25 UTC)

任务书: `outputs/stage5_agent_a/Agent-A_APPS-Plus_Weekend_20261226-27.md`；工作目录 W=`outputs/weekend_20261226/appsplus/`。
控制器: `scripts/weekend_appsplus_controller.py`（单实例锁 W/controller.lock；阶段: evidence→diagnose→revise→gate→mini559→select→freeze→verify241→test→parent_control→direct→analyze）。
主模块 `scripts/weekend_appsplus.py` + `scripts/weekend_appsplus_lib/prompting.py` + `weekend_appsplus_text.py` + `_freeze.py` + `_run.py` + `_analyze.py` + `_sim.py`。

- 父本 P = A0fix R1 `dafd3d69779d`（3555 chars / 3559 B, file sha e532394be865），Mini559 347；Extended R3 `66cf45fa4042` 不可取代 P。
- 证据: A0fix main_v1 R2 的 70 题 parent(P)/4 变体记录 → 选 24 题 (12 rescue/6 protect/6 hard, seed 42)；W/evidence。
- 诊断 1 次调用（9185 字符）；修订 1 次 → AR1 `39bfe7c19d2e`（5557 chars, clause 66617bd4c359）。P0 发现: class Solution 题 I/O 协议缺失（测试集中 260 题 2/260 通过），negative-str 符号, finish=length 等。
- 规则: Gate337 (net>16 或 =16 更短) 晋升；Mini559 >347 才选 AR1；然后冻结→Mini241→测试 1965+559(正式复测 AR1r)→P 对照(仅 AR1 选中)→Direct(仅 gate晋升且 mini>=365)。
- 2026-12-25 18:37: gate 40/337（8 workers, 8 RPM bucket ~6.7 req/min）。

## 2026-12-25 21:01 CST 结果
- Gate337: AR1 236/337 vs P 223/337; rescues 54, regressions 25, net +29 (P +16) → PROMOTED。
- Mini559: AR1 361/559 (P 347, SkillOpt 388) → 选 AR1（tier mini_355_364_partial；Direct 不触发）。
- 冻结 13:01:38Z: freeze/FREEZE.json, final sha 39bfe7c19d2e (clause 66617bd4c359)。下一步: Mini241 → test1965 → test559rt → P 对照 → analyze。
- Mini241 (verify, AR1): 154/241 = 63.90%（历史 baseline S0 140/SkillOpt 163）。
- test1965 (non-Mini800, 正式): AR1 1222/1965 = 62.19% (S0 1142, A0 1196, A1 1120, SkillOpt 1337/1964)。
- test559rt (Mini800 formal K=1 re-test): AR1r 352/559 = 62.97% (dev 361). 全量 AR1 = 154+1222+352 = 1728/2765 = 62.50% vs S0 58.12 / A0 59.93 / SkillOpt 68.31。
- 下一步: P 对照 (verify241 → test1965 → test559r) → analyze。
- P verify241: 143/241 = 59.34% vs AR1 154/241 = 63.90%（+11 题）。P test1965 进行中。
- P test1965: 1211/1965 = 61.63% vs AR1 1222/1965 (+11)。P 全量还需 test559r。
- P test559r: 351/559（AR1r 352）。全量 Test2765: AR1 1728/2765=62.50% vs P 1705=61.66%(+23, CI[-0.80,+2.46], p=.33), S0 1607=58.12%(+121, p=2e-7), A0 1657=59.93%(+71, p=.0026); SkillOpt 1888/2764=68.31%（AR1 −161, p=2e-12）。Direct 未触发(361<365)。class-Solution 260 题 AR1 3 vs P/S0 2（无收益）。
- 终态: 2026-12-26 10:48 CST 控制器退出；全部产物 W=outputs/weekend_20261226/appsplus/。WEEKEND_REPORT.md 为最终报告。
