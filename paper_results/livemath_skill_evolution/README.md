# LiveMath Skill Evolution — 论文成绩档案

> 本目录**独立于 `memory/`**，专为论文写作保留：可直接引用的数据表、逐题证据、Skill 原文、协议说明。
> 所有数字均为统一评测协议下的实测结果（见 §1）。最后更新 2026-12-09。

---

## 1. 统一评测协议（所有数字同一口径）

| 项目 | 值 |
|------|-----|
| Benchmark | LiveMathBench, split `livemathematicianbench_1-3-6_seed42`, **test = 106**（meta 46 / non-meta 60） |
| 模型 | DeepSeek-V3.2（`/model/DeepSeek-V3.2`, aimpapi 网关） |
| 采样 | k=3, temperature=0.0, enable_thinking=false, max_tokens=4096 |
| 评测函数 | `tf_global_v2_math.eval_paired`（base 与候选同 items 串行评，d = cand_pass − base_pass） |
| 基线 | **原始 S₀** = `initial.md`，md5 `68571cb2a6`，1017 chars |
| 统计 | paired bootstrap CI（2.5% 分位下界）；verdict: strong = CI_lower>0；medium = Δ>0 但 CI 跨 0；weak = Δ≤0 |
| 分层 | L3 = meta / non-meta（`is_meta_item`） |
| 成本 | 每 Skill 636 calls（106×3 base + 106×3 cand）；全部 n=106 完整、0 预算溢出 |

> 复现入口：`scripts/midL2_eval.sh`（中间 Skill）、`scripts/g4_L2_eval.sh`（G₄）。

---

## 2. 主结果表（论文 Table 1 候选）

### 2.1 Skill 演化完整轨迹（按原实验晋升时间顺序）

| 顺序 | Skill | md5 | 晋升来源 | 绝对 pass | Δ vs S₀ | 95% CI 下界 | verdict |
|---|---|---|---|---|---|---|---|
| 0 | S₀ (初始) | 68571cb2a6 | 基线 | — | — | — | — |
| 1 | **G₁** | 987b015dfc | Iter1 · Option Comparison 全局晋升 | 0.3805 | **+3.14 pp** | −2.52 | medium |
| 2 | **G₃** | d60bba73bf | Iter1 · Hypotheses 全局晋升 | 0.3994 | **+5.66 pp** | **+0.63** | **strong** |
| 3 | **LEAF1** | 89c7e17765 | Iter1 · Theorem-Level Precision 叶晋升 | 0.4025 | **+5.66 pp** | +0.31 | strong |
| 4 | **LEAF2** | 0c05cbd8a8 | Iter2 · Theorem-Level Precision 叶晋升 | 0.3962 | **+8.18 pp** | **+3.46** | **strong** |
| 5 | **G₄**（终点） | cbab480ae4 | Iter2 · Option Comparison 全局晋升 | 0.3522 | **+0.94 pp** | −4.40 | medium |

> "全局晋升" = 曾成为运行中的全局 best G；"叶晋升" = 仅在某个 facet 叶上胜出、未成为全局 G。

### 2.2 L3 分层（meta 46 / non-meta 60）

| Skill | meta Δ (CI) | non-meta Δ (CI) |
|---|---|---|
| G₁ | +8.70 (+0.72) | −1.11 (−8.89) |
| G₃ | +10.14 (+4.35) | **+2.22** (−6.11) |
| LEAF1 | +12.32 (+5.07) | +0.56 (−6.11) |
| LEAF2 | **+14.49** (+7.25) | **+3.33** (−2.78) |
| G₄ | +9.42 (+1.45) | **−5.56** (−13.33) |

---

## 3. 三个可直接写进论文的结论

**C1. 全局 G 链"先升后退"——终点 G₄ 是最差的一个。**
G₁ +3.14 → G₃ +5.66 → **G₄ +0.94**。Iter2 的 Option Comparison 更新把 G 从 +5.66 拉回 +0.94（相对 G₃ 衰减约 −4.7 pp）。

**C2. 局部（叶）分支产生了显著优于终点的 Skill。**
LEAF2（+8.18, CI +3.46）为全部 6 个 Skill 中最优，且远超终点 G₄（+0.94）。该叶晋升**从未成为全局 G**，其收益未被原算法的全局选择采纳。

**C3. G₃→G₄ 的唯一编辑损害了 non-meta 能力。**
G₄ 相对 G₃ 仅在 Option Comparison 一节新增 1 条规则（其余三节逐字节相同）：
> "Before deeper analysis, test each option's required hypothesis against the problem's givens; if any given violates a hypothesis … strike that option immediately …"

该规则在 select（71 题）上通过全局门控（delta_global +0.056），但在 test106 上使 non-meta 从 +2.22 跌至 −5.56。是一个"select 通过、test 反向"的典型样例。

---

## 4. select → test 迁移（验证信号可靠性）

| Skill | select delta_global（vs 锁定 G，71 题） | test106 Δ vs S₀ | 迁移 |
|---|---|---|---|
| G₁ | +4.69 | +3.14 | ✓ 保留 |
| G₃ | +3.76 | +5.66 | ✓ 放大 |
| LEAF1 | +7.04 | +5.66 | ✓ 保留 |
| LEAF2 | +7.98 | +8.18 | ✓ 最好 |
| **G₄** | **+5.63** | **+0.94** | ✗ **信号失效** |

> 观察：除 G₄ 外，select 信号方向均可外推到 test；G₄ 是唯一 select 看似正、test 实则近乎无效的样例。

---

## 5. 诚实边界（论文须注明）

- n=106、单次 k=3 采样；Δ 的采样噪声约 ±1.6 pp（同一 G₁ 两次独立测值 +1.57 / +3.14）。
- **不得据 test 表现回选历史 Skill 冒充原算法输出**：G₄ 是原算法正式终点；LEAF2 的 +8.18 是**回顾性分析**发现。
- 参考基线：SkillOpt P0d Native = **+7.23 pp**（CI +0.63，strong，1,725 calls）；历史 Original Run E = **+6.92 pp**。本档案的中间 Skill L2 用的是同一测试集与协议，可直接对照。

---

## 6. 产物索引

```
paper_results/livemath_skill_evolution/
├── README.md                         ← 本文件（论文主表/结论）
├── skills/
│   ├── S0_68571cb2a6.md              ← 初始 S₀ 全文
│   ├── G1_987b015dfc.md
│   ├── G3_d60bba73bf.md
│   ├── LEAF1_89c7e17765.md
│   ├── LEAF2_0c05cbd8a8.md
│   └── G4_cbab480ae4.md              ← 终点
└── results/
    ├── G1_L2_results.json            ← 含 per_item_delta 逐题 × k、L3
    ├── G3_L2_results.json
    ├── LEAF1_TP_iter1_L2_results.json
    ├── LEAF2_TP_iter2_L2_results.json
    ├── G4_L2_results.json
    └── mid_skills_SUMMARY.json
```

原始完整产物：`outputs/livemath_midL2_eval_20261209_103125/`、`outputs/g4_L2_eval_20261207_175750/`；v2 保护备份 `outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/`。

---

## 7. 引用该档案

论文中引用本表时建议标注：*"mid-skill retrospective L2, test=106, k=3, paired vs S₀, 2026-12-09"*；并引用 §5 的诚实边界。
