# Val99 同口径基线: S₀ vs SkillOpt 初始 render-skill (Pro) — 2026-12-03

指令 #2: 利用现有 S₀ 缓存补充同口径 Val99 基线对照, **不新增 API**。数据全部复用已有产物。

## 数据源 (0 API)
- SkillOpt 初始 render-skill 的 Val99 selection rollout:
  `outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/selection_eval_baseline/results.json`
  = 99 条, 全部 `agent_ok=True & pass_rate 数值>=0` (无 infra)。
- S₀ Val99 基线: `outputs/rq3/xmodel_evolver_pro_20261203/pro_val_s0_cache.json` (Pro val 394 中同 id 子集)。
- 两集合 id 完全对齐 (sel ids 均可在 pro_val cache 找到, missing=0)。

## 同口径 (共同有效集)
两边都按 `agent_ok==True 且 pass_rate 数值>=0` 过滤后取交集 = **97 题**(S₀ val 内 4 道 infra 题之外的子集)。

| 指标 | S₀ (无 skill / 纯 scaffold) | SkillOpt 初始 render-skill |
|------|------|------|
| hard | **61** | **48** |
| hard_rate | **0.6289** (61/97) | **0.4948** (48/97) |

配对 (S₀hard, sklhard), N=97:
- TT=45, FF=33
- **S₀-pass→skill-fail = 16** (skill 把 S₀ 已解对的题弄错)
- **S₀-fail→skill-pass = 3** (skill 仅救回 3 题)
- discordant=19, 净 = −13, McNemar 精确双侧 **p = 0.0044**

## 结论 / 意义
1. **初始 render-skill (scaffold 渲染出的 skill) 显著劣于 S₀ 基线** (Δ = −0.134, p=0.0044)。即"套上一个 skill"本身不是免费的——初始 skill 文本让 Pro 在 16 道 S₀ 已解对的题上翻车, 只救回 3 道。
2. 由此, **SkillOpt 的"改进"必须在它自己的真实零点上衡量**: SkillOpt 的 history_hard 序列是从这个 **0.4848→0.6289 之前的低点**起步 (step1=0.5051, step2=0.5152 都是相对初始 render-skill 的提升), **并不代表超过 S₀**。S₀ 在 Val99 上是 0.6289; SkillOpt 前 8 步的最高 selection_hard=0.5354 (step8) **仍低于 S₀ 0.6289**。
3. 这印证"同口径 baseline 不可省": 若只看 SkillOpt 内部 history 会误以为在变好, 但与 S₀ 的绝对对照显示当前 SkillOpt 产物尚未追平 S₀。最终三方法评测 (指令 #4) 必须把 S₀ 作为显式一臂, 而非默认 0。
4. 不影响运行 (指令 #2: 不根据中间结果调整算法)。仅作评测口径记录。真正冻结的 SkillOpt best 仍按预注册规则在 20 步后选 (指令 #1)。

## 注 (口径澄清)
- SkillOpt 内部 `selection_hard` (如 0.5353) 的分母是 **99**; 本表的 0.6289/0.4948 分母是 **97** (共同有效集)。两者不可直接对减——前者含 S₀ val 内 2 道 infra 题(按 SkillOpt 口径这些题仍跑出结果并入分母)。上文结论 2 的"仍低于 S₀"用的是 97 口径下的 S₀=0.6289 vs SkillOpt selection_hard(99口径) 的最高 0.5353, 方向成立但量级口径略异; 严格同口径需把 SkillOpt 各步 rollout 也限制到这 97 题重算 — 这属于正式三方法评测 (冻结后) 的工作, 不在此提前做。
