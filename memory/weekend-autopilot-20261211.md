# 周末自主推进 APPS-Plus — 断点/进度 (2026-12-11 起)

## 用户指令要点 (周末自主)
双线 GLM+Pro 完成性能验证、定位算法瓶颈、争取超 SkillOpt。四阶段:
1. 完成现有实验 (GLM soft→routed 自动衔接; Pro skillopt→evolver 自动衔接; 复用合法 S₀; 动态协调网关以等待换稳定, 不缩样本)
2. 保障评测可信 (#201/#205 用真实日志分正常token上限/网关异常/模型真失败; 统一口径; 未知截断≠零; 断点续跑; 只定向恢复明确 infra)
3. 收官即配对分析 (各模型各自, 不互等): S₀/SkillOpt/Evolver 通过率、n_common、净增益、95%CI、McNemar、rescue/regress、缺失敏感性、成本; GLM 另报 Soft vs Routed 直接比较
4. 算法研究: Evolver 未超 SkillOpt 则分析救回不足/负迁移/经验合并同质化/门控/Skill表达, 对照 Flash+GLM SkillOpt, 提最小改进, 独立分支 0API 实现+mock。**不得用 Test 选候选/调参**。正向则析收益来源/适用条件/跨模型一致性。
- Flash 暂停付费; 不新增大规模训练/无依据消融。不可恢复阻塞→留现场切任务。周末提交统一报告。平时只报实质进展/真阻塞。

## 当前进程 & 产物
### GLM (outputs/rq3/glm-5.2/formal_test_20261211/)
- Soft iter2 (md5 b55b174ccb84e3df): pid 46577, soft.launch.log. 2030/2765 @ 03:18, workers4 rpm12, timeout累积25, trunc=0(假阴性#205).
- watchdog 60254 = /tmp/bline_formal_chain.sh: waits 46577 → routed (md5 21ea76e3fdc69ebb) → routed/ 子目录, routed.launch.log. chain.log 记衔接.
- S₀: test_s0_cache.json 2765/2765 (12-07, 合法).

### Pro (outputs/rq3/deepseek-v4-pro/formal_test_20261211/)
- SkillOpt (md5 4b054c26ba70484b): pid 51247, 74/2765 @ 30min, workers4 rpm(3改4). 首行真 finish/ct (#205 修复生效).
- 自动衔接: watchdog pid 100958 = /tmp/pro_formal_chain.sh: 等 51247 → `--arm evolved --skill skill_iter3.md` (md5 06ed548f7126c46b) 全2765 → evolver.launch.log, arm_evolved_test_cache.json. chain.log 记衔接. (evolved skill≠S₀, 走实跑非0请求短路).
- S₀: test_s0_cache.json 2694 (缺71, common=∩).

## 阶段状态
- [阶段1] GLM soft 2630/2765(近完成)→watchdog 60254自动routed; Pro skillopt 223/2765(慢, 28 5xx)→chain 100958自动Evolver
- [阶段2] ✅ #206 已裁决(0 API): S₀ hard/pass_rate 真值可复用; GLM 0 重刷, Pro 重建2728+仅补37条。trunc_audit.py 就绪。
- [阶段1] ✅ **GLM 两臂均完测**: soft(committed b55b174c) done 12-11 18:27; routed(链式, 2761/2765) done **12-12 02:40**. **Pro skillopt done** (2695), **Pro Evolver 完测中** (2673/2765, 5xx 重试重)。
- [阶段2] ✅ #206 已裁决(0 API): S₀ hard/pass_rate 真值可复用; GLM 0 重刷, Pro 重建2728+仅补37条。trunc_audit.py 就绪。
- [阶段3] ✅ 脚本: GLM scripts/bline_test_analysis.py; Pro scripts/pro_test_analysis.py (含McNemar)。**正式 Test 配对结果 (0 API, 逐题 hard=单测通过)**:

  **GLM (per-item n, S₀=test_s0_cache 2765):**
  | arm | n | S₀ | arm | Δ | 95%CI | McNemar | resc/reg |
  |-----|---|----|-----|---|-------|---------|----------|
  | soft(b55b) | 2765 | .5957 | .5931 | **-0.0025 n.s.** | [-.019,+.014] | p=.80 | 271/278 |
  | routed(21ea76) | 2761 | .5962 | .6429 | **+0.0467 SIG** | [+.030,+.063] | p=4.6e-8 | 341/212 |
  - **✅ Routed 臂显著超 S₀ (+4.7pp, CI>0, McNemar p<1e-7); Soft 无增益 (同 Pro SkillOpt 模式)。** S₀-fail 上净增益 routed=+0.306 vs soft=+0.242 (routed 救回更多)。routed 缺 4 题(2726/7091/6692/3844, 无 agent_ok=False, 连续性可忽略)。

  **Pro (SkillOpt done; Evolver 2673 未完):**
  | arm | n_common | S₀ | arm | Δ | 95%CI | McNemar | resc/reg |
  |-----|----------|----|-----|---|-------|---------|----------|
  | skillopt(4b05) | 2691 | .7949 | .7759 | **-0.0190 SIG↓** | [-.033,-.005] | p=.011 | 168/219 |
  | evolver_iter3(06ed) | 2671* | .7978 | .8057 | **+0.0079 n.s.** | [-.005,+.021] | p=.28 | 180/159 |
  - *Evolver 仍在上报中(最终 n 会变). 当前:**SkillOpt 在 Pro 显著低于 S₀(-1.9pp); Evolver 略正但不显著**。rebuilt/orig 两基线一致(SkillOpt 均显著负)。

  **跨模型关键对照**: **GLM routed(gate=routed/A_routed 口径) 是唯一显著超 S₀ 的臂**; 两模型 soft/skillopt(soft-net 口径)均不超且 Pro 显著负。→ **算法瓶颈集中在 soft-net 选择口径**, routed(hard S₀-fail 口径)有效。
- [阶段4] 进行中: 瓶颈=soft-net 选择噪声 (val rescue≈regress, k≈1 题级噪声); routed 口径救回有效。已有 GLM+Pro 实证。
- **⚠️ 补偿缺项**: Pro S₀ 重建 2728 仍缺 37 条 api-fail (见 s0_missing_37_20261211.json), 网关空闲时补跑。

## ✅ #206 已裁决 (2026-12-11 0-API 核实): #196 是 **token 统计污染**, S₀ hard/pass_rate 是真值, 合法可复用
**结论**: 缓存 S₀ 的 token (prompt/ct 动辄 10⁵~10⁶) 是被 #196 注入污染的**假计数** (ct/s p50=72k, p90=245k >> autoregressive 物理上限 ~200 tok/s), **但单测评分是真实跑出来的**。证据链:
- Pro 11-27 `calls_test_s0.jsonl`: 2765 真实评分, 仅 37 条 api 失败(-3哨兵); cache(2694) vs calls hard **0 mismatch**。
- **关键判别**: 长流(ct≥16384, 受注入) pass_rate_mean=0.822 ≈ 短流 MID(0.750) → 注入未截断代码, 模型真跑完, hard 真值。 (若长流是截断代码, pass_rate 应系统性低 → 实际更高, 排除)
- GLM `calls_test_s0.jsonl`: 2765/2765 全真实评分, 0 哨兵; cache vs calls **0 mismatch**; hard_rate=1647/2765=0.5957 与 summary 吻合。22 timeout+4 conn 均已重试落盘(cache 非正常项=0)。
- **协议一致**: GLM S₀ (stream=true, thinking_off, max=16384) == 当前 GLM 臂协议 → **0 重刷**。Pro S₀ (stream=false, thinking=server_default) vs 当前 Pro 臂(stream=0, thinking_off) 仅 thinking 差异, 需评估但属 S₀ 原协议, 不擅改。
- d5(`s0_cache_test_d5.json`) 全 hard=0/agent_ok=False/-3 = **infra 全降级, 无效, 弃用**。
- **行动**: GLM S₀ 直接复用完整 2765。Pro S₀ 从 calls 重建 (2728/2765 有评分), 仅需补跑 **37 条 api 失败题** (最小 API, 属"仅恢复缺失记录")。**不重刷全量**。
- 推翻原"#206 阻断"判断: 缓存 hard 合法; 之前把它当"全污染不可用"是基于只看 token 量, 未区分推理 vs 记账污染。
- 详见 docs/phase2_issues_202611.md #206 (已更新)。

## 关键事实
- #205: 修复前 runner 的 truncated=0/ct=0 是跨线程 TLS 假阴性。GLM 本次臂用修复前代码→无法 online 截断审计, 但 hard=真实单测真值; hard=1可信, hard=0若含截断→臂偏低(保守)。Pro 用修复后代码→真ct。
- 冻结 skill md5/路径见 memory/glm-formal-test-20261211.md, memory/pro-test-reflush-201-20261211.md.
- 预算 APPROVED: glm_test 3318/臂串行, pro_skillopt 3800, pro_evolver 3500, pro_test 3318.
