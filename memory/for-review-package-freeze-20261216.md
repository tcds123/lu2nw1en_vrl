# for_review 交付包复盘与候选冻结（2026-12-16）

## 范围与边界
- 任务：对 `for_review/` 交付包做全局研究复盘 + 验收 + 生成 `REVIEW_HANDOFF.md`（交 ChatGPT 二轮审阅）。
- 0 API、不启动新实验、不改核心算法/冻结协议、不删原始证据、不用最新源码冒充历史运行代码。
- 候选冻结快照（分支 `evolver-v2-evidence-anchored`，基点 `accf3c3`，快照时刻 2026-12-16 11:30 +0800，147M / 7022 文件 / 161 个 code/*.py）。**不宣布最终验收通过**，由 ChatGPT 二轮决定。

## 本次修正
| 项 | 前 | 后 | 依据 |
|---|---|---|---|
| Flash SkillOpt vs S₀ 口径 | cap-300（val头100 S₀）混比 test2765 | 全量有效配对：SkillOpt 显著低于 S₀（−1.70pp, p=3.3e-08）；cap-300 标为不可比子集 | `flash/flash_baseline/flash_audit.json` |
| GLM 四臂 | Soft 误标为 SkillOpt，得出"Routed>SkillOpt" | 真 SkillOpt +8.83（n2752）、Routed +4.67、Routed−SkillOpt −4.22、Soft −0.25 n.s.；旧结论撤销 | `glm-5.2/glm_all_pairs.json` |
| meta/non-meta | 仅总量 | 分 meta46 / non-meta60 | `livemath_v32/common_paired` |
| SkillOpt skill 打包 | 仅不可复现 cand_md5 | 附 `best_skill.md`（md5 785ad8170f2a，权威） | `skills/skillopt_p0d_785ad8170f2a.md` |
| README verify 计数 | 23 PASS +1 skip | 29 PASS / 0 FAIL / 1 SKIP | 实跑 `verify/offline_check.py` |
| MANIFEST | 无 | 34 实验（32 completed / 1 completed_not_in_package / 1 abandoned）+ 3 retraction | `MANIFEST.json` |

## 发现的 git 工作树异常（未擅自改动原始证据）
1. **GLM `arm_skillopt_test_cache.json` 被"改名后删"**（`RD`），目标 `soft/` 只剩 summary。经哈希核实：HEAD 版本 md5 `b6f6df4f…`、469786 B，**与 `soft_test_cache.json` 逐字节相同**，summary 写明 `soft_traj_v2` skill → 该文件就是已撤销的"Soft 误标为 SkillOpt"原件。可安全丢弃（内容仍在 soft_test_cache.json）。summary 被 rename 到 `soft/`，建议 `git checkout` 留原位（原位无歧义）。
2. **Pro `arm_evolved/skillopt_test_cache_recovered.json` 两处 `D` 删除**：与 HEAD 逐字节相同（7042a3e3…、5687f487…），且内容等价于 `_recover_20261214/` 对应文件；verify 只读 `_recover_20261214/`，**无影响**。
3. review 错误路径：offline_check 中 Pro 路径 `deepseek-v4-pro/...` 正确（我已先误写为 `pro/...`，实际 `pro/` 是另一目录）。

## 教训
- 任何"改名后删"的 git 异常，先 `git show HEAD:<path> | md5sum` 对比现存字节；同名同尺寸文件不代表同内容。
- 头 100 val 基线 ≠ test 基线：跨口径比 pass rate 是 Flash 误判的根因。

## 二轮补正（2026-12-16 11:30 CST）
- 快照规模更新：147M / 7022 文件（原 142M/6970）。
- `REVIEW_HANDOFF.md` 新增 **§12 终验收报告（§七 十项）**：目标判定为**部分达成**——内部自洽 + 证据等级标注达标，端到端可复现不达标（B1/B2 需 API+权重）。明确"候选冻结、不宣布最终验收"。
- `build_manifest.py` 修：SkillOpt P0-D 指回 `skillopt_L2_L3_test_results.json` + 下界预算 1481；GLM 三臂显式 cache 路径；GLM NB v2-full 置 abandoned（iter1 停滞、PID 108514 已死、calls 14300）；V3.2 S0 置 completed_not_in_package；Pro Evolver rf 补 `evolved_arm_skill/skill_iter3.md`。
- 重生成 MANIFEST 相对人工校正态 9 处刻意差异、0 空哈希；verify_offline 27/0、offline_check 29/0/1 全绿。
