# APPS-Plus 专项离线复核 · External review

**先读[第三轮最终报告](285be1c/round3/report_round3.md)。** 第三轮更正了第二轮对 137 条 D5/v2 差异的归因：128 条在修正审计适配器后消失，9 条才是实际的 D5 stdout 解析差异。历史报告与原始分数保留，旧归因和受影响的派生数字以第三轮为准。

| 想看什么 | 入口 |
|---|---|
| 最终结论、实验范围和证据边界 | [第三轮报告](285be1c/round3/report_round3.md) |
| 多用例语义、覆盖率和历史影响 | [判题语义](285be1c/round3/judging/multicase_semantics.md) · [重放汇总](285be1c/round3/judging/contract_replay_summary.json) · [历史影响](285be1c/round3/judging/historical_impact.md) |
| 技能原文、父本差异和逐题证据 | [父本差异](285be1c/round3/skills/skill_diffs.md) · [逐题对照](285be1c/round3/analysis/step3_vs_step8_cases.md) · [候选配对](285be1c/round3/analysis/candidate_pairwise.md) |
| 下一版算法和实验条件 | [最简算法](285be1c/round3/design/minimal_algorithm.md) · [实验提案（未执行）](285be1c/round3/design/experiment_proposal.md) |
| 如何复现 / 文件校验 | [复现说明](285be1c/round3/README.md) · [SHA-256 manifest](285be1c/round3/manifest.json) |
| 第二轮历史背景 | [第二轮报告](285be1c/round3/round2/report_round2.md) · [原第二轮目录](285be1c/285be1c-20261217-104509/) |

`285be1c/round3/` 本身就是可单独放入 GitHub 的完整评审材料目录，已内附第二轮报告及关键证据，无需额外传递 ZIP 或旧运行目录。第三轮只核查历史 Bolton Validation；未读取 Test 或历史 Test 逐题缓存，未启动训练、未调用模型 API。外部读者可依据包内证据重算统计；重放历史程序还需经授权访问原始 Val 和已验证的 Stage 5 jail。
