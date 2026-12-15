# Overnight 自主研究: Thinking 模型 Skill 自进化 (2026-12-14 19:00 起)

## 用户目标
至少一个真正可用的 Thinking 模型 (V3.2 / V4.1-Flash / GLM-5.2 任一) 完成 Skill 自进化闭环; 若小规模正向
→ 正式 select71 基线 + v2-full 两轮进化。**正式 GLM NB 实验保持配置不变。**不看运行时长, 看科研结果。

## 关键裁决: 何为 "Thinking ON" (用户要求 + 本轮证据)
- 字段名/HTTP200/简单题正常 都不足以证明 Thinking。
- **原生证据 = `denoising` / `incompleteness`** (尽力求索: 模型不一定能解的问题, 解出来即为自身产物) 或真实或更强结果证明。这是深度思考的定义性特征。
- 证据链: 小型对照 (简单题, 只有真思考链才在预算内解出) + 真实科研题完成度 + 证伪探针 (要求证明已知为假的事实, 观察思考链是否暴露拒绝)。
- 用户: "偶然解出不足为奇, 不回性问题利用仍是思考的表现。"

## 本轮已有证据
- **字段矩阵 (简单 LiveMath 题 202602:41, 4096)**:
  - V3.2: reasoning_effort=high/medium → reasoning_content 非空、ct 打满、content 空 (真思考, 但 4K 不够); 无字段/thinking.type/enable_thinking → 极短 content, 无 reasoning。
  - GLM: **所有字段都跑满 4K** → GLM 默认即思考, 字段无法关闭也无法加强 (报文是空转 vs 思考无法区分 → GLM 不可作对照片)。
  - 202602:41 = 回性问题 (假设其结论, 推出反例), 深度思考会消耗极多预算。
- **Flash (既有探针 18:5x)**: 16K [2525✓/0210✗/0241 len]; 32K [2525✓ 9.8K tok/0210✓ 14.8K/0241 len 32K]。→ Flash 反复在 0241 截断。
- **V3.2 12 题 @32K reasoning_effort=high**: 0241 stop 19.7K tok B; 0210 stop / 0216 stop A ✓ / 2512:2 stop / 2551 stop; **2525 = 死循环 "A. A. A." 32K**; 2516 = 暴力枚举 32K。→ 思考可结束, 部分题发散。
- **旧观察**: V3.2 当年全 NB run 得 val 0.106, 但 202602:41 在 16K/32K 下均截断 → 该题被判 0, **历史 V3.2 结果可能已含 thinking 且存在截断零分偏差** (待核实 s0_cache 是否 truncated 字段)。

## 进行中
- GLM 6 题默认模式 (thr_glm6_A): 请求发出 ~7min 未回 → GLM 默认即越长思考? 待定。
- Flash 0241 深度 trace 分析 (为何反复强制证明)。
