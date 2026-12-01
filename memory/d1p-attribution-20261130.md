# D1′ 回归归因实验 (185 道回归题两臂重生成) — 2026-11-30 起

**定位**: P0。目标是拿到**代码级证据**来判定 185 道历史回归题在重生成下的类别,
不是"重跑到正向"。脚本: `scripts/rq3_d_regress_attribution.py` / `scripts/rq3_d_run.sh`。
产物: `outputs/rq3/deepseek-v4-pro/d1p/` (items/ pairs/ calls.jsonl manifest.json d1p_report.json)。

## 预注册设计 (结果前固定)

| 项 | 值 |
|---|---|
| 模型 | deepseek-v4-pro, temp 0.0, max_tokens 16384, thinking server_default, rpm 12 |
| Arm A | 原 S₀ skill, sha 40c8886c… (1797 B) |
| Arm B | 原 Arm1 skill, sha 5be5cdf5… (3361 B), 与 meta 一致 |
| 题集 | 185 道回归 (S₀ pass & Arm1 fail, 有效配对 2676 的可复现交集) |
| 调用顺序 | 每题 A → B, 串行; 每 arm 完成即落盘 (items/{id}.{arm}.json) |
| 单 arm 超时 | 600 s 外框 (Popen+killpg); 超时 → Infra 记录, 不进四类 |
| 四分类 | reproduced / not_reproduced / flipped / both_fail; infra 单列 |

**适用边界 (必须随结果一起报)**: 185 题是按历史回归结果选出的诊断集合,
其重测结果**不能**用来估计 Evolver 在测试集上的总体退化率或总体效果;
对未复现的题, **不得**把新生成的错误强行解释为历史回归的原因。

## 进度

- [x] 工程验收批 20 题 (id 按号排序前 20, 结果前固定): 20/20 配对落盘, response/code/usage/wall/fail_reason 齐全
- [x] 剩余 165 题 (rest165.ids): 165/165 配对落盘, 结束于 2026-12-01 00:57
- [x] 报告 `--report` (185/185, missing=0) + 六假设分析 (见下)
- 调用量: 370 逻辑请求, **344 合法 arm + 26 infra arm** (逐 arm 600 s 外框超时, 事件 ~600 s 墙上时间)

## 全量结果 (185 题, 2026-12-01 `--report`)

| 类别 | n | 含义 |
|---|---|---|
| not_reproduced | **76** | 新 S₀ Pass / 新 Arm1 Pass → 历史回归**未复现** |
| reproduced | **49** | 新 S₀ Pass / 新 Arm1 fail → 历史回归复现 (其中 hard=1 的 Hard 类 21 道, pass_rate 0/0.33/0.67) |
| both_fail | 20 | 两臂皆 fail |
| flipped | 20 | 方向翻转 (新 S₀ fail / 新 Arm1 Pass) |
| infra | 20 | 至少一臂 600 s 超时 (26 个 infra arm: A_s0 超时 13 / B_arm1 超时 13, 其中两臂皆超时 6 题) |

**非 infra 165 题的左右分布**: S₀ pass 116 / fail 49; Arm1 pass 96 / fail 69 → 净 −20。
同配置同 skill 的重生成下, 这一子集净变化仍是负的, 但 185 题集合按历史回归挑选, **不能**外推为总体退化率。

**最大事实**: 76/165 (46%) 的历史回归**复现不了**。历史回归题在 Pro + temp 0.0 + 同 skill 下并不稳定,
回归计数中采样波动占比很大 (与验收批 13/17 一致)。

**复现的 49 道分布**: 32 道 pass_rate=0.0, 4 道 0.33, 13 道 0.67 —— 2/3 是**部分通过**,
说明多是"少数测试用例错"而非崩坏。按 fail_reason 定型 (armB):
stdout mismatch 31 (29 道输出值与历史不同, **没有一道是逐字相同** → 不是判题器抖动, 是模型给出不同答案);
nonzero 10; RuntimeError 5; timeout 3。

**flipped / both_fail 的新 Arm1 全部 hard=0** → 这些题在新生成里本来就不可能通过
(与 A_s0 同步失败或翻转为 S₀ 失败), 不构成"skill 把题做坏了"的证据。

**infra 与延迟**: 超时集中在长时间思考后仍 Pass/部分通过的题 (10/30/60 s 桶里 not_reproduced 分别 25/26/6,
>300 s 桶里则多为 reproduced/infra)。典型 case: id 5052 A_s0 600 s 超时而 B_arm1 484.7 s Pass;
7094 / 884 / 7023 同型。⟹ 历史 Arm1 失败里至少有一部分是**当次生成长度/时延吃满**,
定位为 infra 而非模型能力问题。

## 六假设裁决 (基于上述证据)

| 假设 | 裁决 | 证据 |
|---|---|---|
| 随机性与模型波动 | **主因 (高置信)** | 46% 未复现; 复现的 49 道里 2/3 是部分通过; temp 0.0 下仍如此 |
| 输出格式经验过度泛化 | **部分成立 (中)** | 复现失败的 31 道 stdout mismatch 是"输出值不同", 未见"格式变形"模式; 但 hard 类 21 道复现失败不排除泛化 |
| 入口规范冲突 | **无证据** | 复现失败中 RuntimeError(NameError/入口) 仅 5 道, 且 185 题中 class 风格极少 (D3 §A2) |
| 算法逻辑负迁移 | **弱支持 (低)** | 复现失败的 29 道输出值不同不能区分"逻辑错"与"同一思路采样差异" |
| 经验之间相互干扰 | **不可判定** | 单 skill 重生成无法分离条款贡献; 需 D3 路径 B 的定向条款配对 |
| 失败池覆盖不足 | **未涉及** | 属 D2′; 本实验不提供该证据 |

**适用边界 (必须随数字一起报)**: 这是 185 道按历史回归选出的诊断集合, 其重测结果不能估计 Evolver 在
测试集上的总体效果; 未复现的题, 其新生成代码里的错误不得解释为历史回归原因。

## 验收批的分类结果 (仅工程验收, 不作为继续与否的依据)

| 类别 | n |
|---|---|
| not_reproduced | 13 |
| reproduced | 2 |
| flipped | 1 |
| both_fail | 1 |
| infra | 3 |

在 17 道非 infra 题中 13 道未复现, 与全量 76/165 = 46% 同向。

## 期间发现 (详见 `docs/phase2_issues_202611.md`)

- #141 子进程假死 (共享进程组 timeout -s KILL) — 已修
- #142 manifest 被 GLM 探针误覆盖 — 已恢复并留审计字段
