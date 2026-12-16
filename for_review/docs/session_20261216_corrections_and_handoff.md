# 2026-12-16 会话记录：交付前更正 + REVIEW_HANDOFF.md

> 性质：第二轮审阅前的自审与更正。本会话**未启动任何新真实 API 实验**，未修改运行中实验、核心算法或冻结协议。

## 一、本会话实际改动（逐项，before → after）

| # | 文件 | before | after | 依据 |
|---|---|---|---|---|
| 1 | `results/README.md` "Flash 口径矛盾（未解决，如实并列）" 节 | 标为"未解决矛盾"，两口径"不可混比、无法给出一致结论" | 改为"全量有效配对叠 cap 子集"：全量 2765 有效配对各 SkillOpt vs S₀；说明 cap-300 子集其 S₀ 基线 `val100`（详见 before/after 见 git diff） | `flash_baseline/flash_audit.json` CD_test2765；`rl/train/verl1/outputs/crossmodel_baseline/appsplus-skillopt-flash-20261111-v2/train/selection_eval_baseline/results.json`（100 题全在 val、0 在 test）；`appsplus_capped_seed42` 切分 | 
| 2 | `README.md` §3.3.4 表末 ⚠️ | "未解决矛盾…查看间 0.7074 vs cap300 0.7033 > S₀ 0.58" | "✅ 口径已复核：全量 2765 同题模型/evaluator（`_evaluate_d5`），SkillOpt 0.7074 **显著低于** S₀ 0.7244；cap 子集 S₀ 实为 val395 头 100 题，与 test2765 零重叠，不可比" | 同上 | 
| 3 | `README.md` P3 跨模型痛点 + §8 "未解决矛盾" | Flash 写作"SkillOpt 与 S₀ 矛盾（全量 0.707<0.724 vs cap300 0.703>0.58）" | 归为"已复核口径"：Flash 全量 SkillOpt<S₀（p=3.3e-8），故 Evolver>SkillOpt 是"SkillOpt 有害"；cap-300 为 val100 子集不可比 | 同上 | 
| 4 | `RESEARCH_STATUS.md` RQ1/RQ8/§RQ6 表 | "GLM Routed +4.67pp [已证实] 显著（vs 语境混淆）+8.83"；"Flash SkillOpt vs S₀ +1.0pp (n.s.)" | 拆分 4 臂：真 SkillOpt vs S₀ +8.83 / Routed vs S₀ +4.67(p=4.6e-8) / Routed vs 真 SkillOpt −4.22(p=1.7e-6) / Soft vs S₀ −0.25(n.s.) 加注①；Flash 行改为 SkillOpt −1.70pp(显著↓)；RQ6 标 Routed "中" | `glm-5.2/glm_all_pairs.json` arm_sizes/pairs；`flash_audit.json` | 
| 5 | `README.md` §3.3.1 加"离线 meta/non-meta 拆解"表；P4 痛点更新 | 之前只有"确定：math 增益含 meta 规约成分。不确定：非 meta 60 题上的增益大小" | 卸载中间表：G₁/G₃/LEAF1/LEAF2 在 meta(n46) 显著、非 meta(n60) CI 全跨 0（G₃/LEAF1/LEAF2 点估计 +0.6~+3.3pp，G₁ 略负）；画为"推理能力"信号在非 meta 尚未证实 | `results/livemath_v32/midL2_eval_*/...L2_results.json` 的 `L3.meta` / `L3.not_meta` | 
| 6 | `paper_results/README.md` | 旧 12-14 快照：Flash 71 全 0、GLM LiveMath S₀ 0.1878 v2-full 进行中、GLM routed +4.12 test2761 | 改为历史保留稿 + 顶部"已合并，以 README §3.3 为准" + 更正项/仍成立表；保留 §1/§2 原始表 | 同上各 | 
| 7 | `skills/README.md` + `skills/skillopt_p0d_785ad8170f2a.md` | 包内无 SkillOpt P0-D skill 全文；hash 口径不明 | 复制 `best_skill.md`（md5 `785ad8170f2a`, 7333B）入包；注明 ledger `94031ea359d` 为不可复现 json cand_md5，统一用文件 md5 | `/data/zhuldz/skillopt/outputs/p0d_native_rerun_20261130/best_skill.md`; `docs/weekly_report_20261215.md` L85 | 
| 8 | `MANIFEST.json` | skill_hashes `785ad8170f2a` 仅一行；无 skill_files | 补 sha256 与 packaged 路径；新增 `skill_files` 段；generated_at 更新 2026-12-16 | 文件实际 sha256 | 
| 9 | `verify/offline_check.py` | 23 PASS / 1 SKIP | 新增 A3b（SkillOpt skill md5）、G1（Flash 全量配对）、G2×4（meta/non-meta 拆解）→ **29 PASS / 0 FAIL / 1 SKIP**；verify_offline.py 仍 27/27 | 新增项即本表 1/5/7 的机器复核 | 

## 二、未修改（保持现有结论）
- 两 verify 脚本的核心 27/23 项全部维持通过。
- 所有 `results/` 原始 cache 未动。
- 冻结协议、算法源码、运行中实验未动。

## 三、教训
- 旧 `paper_results/README.md` 的"GLM routed +4.12"是 test2761 口径的 Soft 对照，与真臂（n2752/2748/2761/2765）不可混；跨臂数字必须以 `glm_all_pairs.json` 的 n_common 复算为准。
- cap 子集（env_num 受限）的"基线"很可能是 val 切分头 100 题，与 test 零重叠——引用前必须核 `split_manifest.json`。

详见 `for_review/REVIEW_HANDOFF.md`。
