# LiveMath 选择机制 0-API 核实 + 共同配对 (裁决 12-09 第4条)

P0 方向: **选择机制**。先 0-API 核实 G1/G3/LEAF1/LEAF2/G4 在共同 test 集上的有效集合、参考基线、直接配对; **不以 L2 反选最终 Skill**。

## 关键病根 (裁决点名)
四组"净增益反推"用的是**各自 paired eval 批次的不同 S₀ 基线** (k=1, identity σ≈0.2) → 净增益不可直接横比, **不能据现有 delta 宣称 LEAF2 最优**。

## 0-API 审计 (outputs/rq3/_gate_study/livemath_selection_audit.json)

共同有效集合 n=106 (五 skill 逐题均有效)。

| skill | Δ vs 自批 S₀ | ciL | mean_pass | 判定 |
|---|---|---|---|---|
| G1 | +0.0314 | −0.0252 | 0.3805 | CI 跨 0, 不显著 |
| G3 | +0.0566 | +0.0063 | 0.3994 | 显著 |
| LEAF1 | +0.0566 | +0.0031 | 0.4025 | 显著 |
| LEAF2 | +0.0818 | +0.0346 | 0.3962 | 显著 (点估计最高) |
| G4 | +0.0094 | −0.0440 | 0.3522 | CI 跨 0, 不显著 |

直接两两配对 (Δa−Δb, 同题; **仍含各自基线口径差**, 仅稳定性参考):
- LEAF2−G4 +0.0723 (ciL +0.0094) — 唯一 ciL>0 的 skill 间差。
- LEAF2−G1 −0.0503, LEAF2−G3 −0.0252, LEAF1−LEAF2 −0.0252 — **LEAF2 对 G1/G3/LEAF1 的 CI 均跨 0**, 点估计甚至低于 G1/G3。
- G3−G4 +0.0472 (ciL −0.0220), LEAF1−G4 +0.0472 (ciL −0.0189) — 跨 0。

**结论 (审计层)**: 现有 L2 反推**无法确认 LEAF2 最优** — 它对 strongest 同伴 (G3/LEAF1) 无显著优势, 仅对 G4 显著; 且各基线不同, 横比无效。必须用**共同 S₀ 基线**重评才能定论。

## 共同配对修复 (同批 S₀ 采样)
- 病根: 历史各 skill paired eval 各跑一批 S₀ (k=1) → 基线浮动混入。
- 修法: 一次 S₀ k=3 (106 题) 作**唯一**基线; 各 skill k=1+k=3 评 (逐题 d = cand − 同批 S₀ 均值)。
- 脚本: `scripts/livemath_common_paired.sh` (#198 修复: 键名 bug + 逐 pass 落盘断点续跑)。
- 输出: `outputs/livemath_common_paired_<ts>/SUMMARY.json` (common S0 + 各 skill k1/k3 delta+ciL+per_item)。
- **选择规约**: 即使 SUMMARY 出来, 也**不据此反选最终 Skill 来部署**; 仅用于研究"选择机制是否可信"。

## 运行 (12-09 15:24)
- **根因 #198b**: 反复 `KeyError: <G1 全文>` 不是脚本 bug — heredoc `python3 -c` 的 `body` 经 `te\n`/`Traceback` 被解释器看作 `if __name__=='__main__'` 补全机制读 stdin, 行号与 source 错位, 真实异常被吞成 "KeyError at line 65"。sub-skills 的 `run_one` 本身对 pass_rate=None 是安全的 (不会用 skill 文本当 key)。**修**: 抽成 `scripts/livemath_common_paired_eval.py` (无 heredoc), 加逐 skill `SUMMARY.partial.json` 落盘 + 显式 traceback; `.sh` 改为调用该 .py。
- **运行**: PID 37841 (wrapper) / 37866 (python), `outputs/livemath_common_paired_20261209_152410`, 复用 151951 的 S₀ k3 (106, mean 0.3396, 来自 150149 的 300 真实调用批次)。进度: **G1 k1 d=+0.0472 (ciL −0.0314) n=106** (点估计比审计 +0.0314 高, 仍跨 0)。
- 预算 ≈ 2438 calls; 预计 ~40min。

## 共同配对完成 (12-09 08:43Z, SUMMARY.json, 2120 calls, 0 budget-exceeded)
共同 S₀ k=3: 106 题, mean 0.3396 (62 题 0 分 / 27 题满分 — S₀ 几乎二元, 效应锚在 S₀-fail 题)。

| skill | k1 Δ (ciL95) | k3 Δ (ciL95) |
|---|---|---|
| G1 | +0.0472 (−0.0314) | **+0.0849 (+0.0314)** |
| G3 | +0.0094 (−0.0723) | +0.0535 (−0.0157) |
| LEAF1 | +0.0094 (−0.0692) | +0.0692 (−0.0000 边界) |
| LEAF2 | +0.0472 (−0.0346) | +0.0566 (−0.0031) |
| G4 | +0.0000 (−0.0723) | +0.0566 (−0.0094) |

**同基线两两配对 (Δa−Δb, 同题, bootstrap 5000)**:
- **k3: 全部 10 对 ciL95<0** → 五 skill 在共同 S₀ 下**不可区分**; 最大差 G1−G3 +0.031 (ciL −0.031)。
  → 修正审计层结论 (此前"LEAF2−G4 显著"来自各自不同 S₀ 基线 × 不同题集): 共同基线下 **LEAF2 连对 G4 都无显著优势**。
- k1: 同, 全部 10 对 ciL95<0。

**结论 (裁决第4条)**: 在共同基线下**无法确认 LEAF2 最优, 且无法确认任何 skill 优于任何其他 skill**。审计层"LEAF2 最优"是基线口径伪影。**不据此部署任何 skill**。

### k 效应 — 选择机制不稳定的直接证据
- 同题 k1 与 k3 符号一致率 ~60–70% (G1 23/31, G3 19/30, LEAF1 23/30, LEAF2 20/31), Spearman 0.63–0.71。
- **k1 里 G1 与 LEAF2 完全相同 (d=+0.0472, 逐题差值全 0)**; k3 分叉 (G1 +0.0849 vs LEAF2 +0.0566)。即单次采样下两候选被读成"一模一样"。
- 选择一致性: k1-selected 逐题 winner = G1 83/106, k3-selected = G1 70/106 — 选择极不均衡且随 k 漂移。
- 非对称性: 得分上升集中在对 S₀-fail 题 (k3 G1: up 题 S₀ 均值 0.12, down 题 0.82) — skill 救活难题也偶伤容易题 ≈ 二元翻转噪声。
- **含义**: k=1 的选择/门控在这类二元任务上基本是抛硬币; k3 也只是刚好把点估计推过 0, 跨 k 不可复现 → 历史"skill A 优于 skill B"的净增益外推应视为不可靠。

## 裁决第4条处置
G1/G3/LEAF1/LEAF2/G4 共同集合、共同基线、直接配对均已完成; "尚不能确认 LEAF2 最优" → 已**证伪** (Δ<0.032, CI 宽, 跨 k 漂移)。最终部署 skill 的 L2 反选**不采用**。
