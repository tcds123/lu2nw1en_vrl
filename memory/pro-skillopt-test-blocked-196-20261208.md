---
name: pro-skillopt-test-blocked-196-20261208
description: Pro SkillOpt 正式 Test 现有全部行作废 (261 行中 162 被服务端注入长流污染); 根因=skill 作 system role 触发 Pro 路由注入, 非 timeout/max_tokens 问题; 需用户裁决 skill 注入位置
metadata:
  type: project
---

# Pro 三方法正式对照 — SkillOpt Test 线阻塞 (#196)

## 已确证 (受控探针, 0 额外 API 浪费)
- Pro 路由对 **SkillOpt best_skill 作 system role** 的请求注入**确定性长流** (pt/ct 100k~324k, 无视 max_tokens=16384)。
- 同 skill 全文作 **user 前缀** → 正常完成 (msg4: 30.4s hard=1)。tiny-system 或 无 system → 正常 (pt~710)。
- 服务端 usage 计数字节级精确; 注入与流式/非流式无关, 非流式反而可能 >600s 阻塞 → 进程"挂起"。
- 故 #195 (显式 max_tokens) 假设被证伪; #193/#194 之"timeout/流式"诊断只是表象。

## 数据处置
- `calls_arm_skillopt.jsonl` 261 行中 162 行污染 (ct>100k) → 全部 Pro SkillOpt Test 行作废。
- cache 463→99 (仅保留从未被污染的行, `.pre196.bak`/`.pre196_stopped.json`/`.pre196_run1.x.json` 三份备份)。
- 工具: `scripts/rq3_contam_lint.py` (lint), `scripts/rq3_purge_contam_cache.py` (带备份删除), `scripts/rq3_skillopt_test_launch.sh` (runner+watchdog 一体, 显式 --out-dir)。

## 结论边界 (重要)
- 此前一切 Pro SkillOpt 切片 / 配对 (S0 0.787 vs arm 0.781 on 442 题) **不可引用** — 样本被污染时段主导。
- 官方 `outputs/rq3/deepseek-v4-pro/arm_skillopt_test_summary.json` / `rq3c_paired_report.json` 是否源于同一污染时段 **待核** (不得用 Test 选参)。
- 不影响训练/定型阶段: Evolver/SkillOpt 两线训练均非"skill-as-system" route。
- **S₀ Test 基线复核 (0 API)**: `test_s0_cache.json` (Nov 25-27, 2694 题) 早于 12-03 SkillOpt 实验, 为**文本 S₀**的合法注入组基线; `calls_arm_skillopt.jsonl` 不存在 S₀ 记录。
  但 Pro 路由注入看似与 skill **内容**有关 (msg4=S0 合成却正常), 故 S₀ 历史的注入/非注入口径**未核**; 正式配对时更稳妥是在冻结 skill 下用注入-free 口径重抓 S₀ (`frozen_test_s0_cache.json`), 不单靠 Nov 历史。

## 12-09 复核更新 (时间边界)
- 注入仅见于 11-26~11-27 的 Pro 调用 (2833/2950); **11-25 train/val s0 未注入** (ct max 99.9k), **12-09 Iter3 eval_net 与 A/B 探针均未注入**。
- 故"skill 作 system 即注入"是时段现象, 原协议 (system role) 现已可用 → 撤回 user-prefix 正式切换计划 (用户裁决同步暂缓)。
- 遗留: Evolver S₀ 一侧 val cache 来自 Flash 平台基线 (物理 Pro); 11-25 arm1 同。Test 不启动。
- 探针脚本: `scripts/rq3_inject_ab_probe.py`; 日志 `outputs/rq3/_probe/_logs/inject_ab_*.jsonl`。

## 待用户裁决 (12-08 原稿, 部分已被 12-09 复核取代)
1. **skill 注入位置**: user 前缀 vs system role (后者在 Pro 路由上被注入, 不可用)。这是**协议/口径变更**, 不擅自改。
2. **覆盖率要求**: 若不改口径, 注入行只能终期剔除; 若覆盖 <95% 正式结论不成立。
3. Iter3 / #190 freeze / 3-method 配对: 均可 0 API 推进到"待新 skillopt"状态。

## 关联
- [[glm-evolver-v2-design-20261208]] [[glm-evolver-v2-impl-20261208]]; Issue #196
