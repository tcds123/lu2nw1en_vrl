#!/usr/bin/env python3 -I
"""
评审修正版: Flash 12 配置三项诊断 (离线, 0 API)
修正评审 §二.3 指出的 3 个统计 bug:
  1. 题级截断被末次覆盖 → 从 samples.jsonl 重建 0/1/2/3 次截断
  2. skillopt_gain_audit.py:222 NonMeta 均值误用 m_nontrunc → 用正确 NonMeta 子集
  3. 直接 Evo-Opt 区间不能用两份对 S0 区间拼接 → 题级配对 bootstrap
产出评审 §二 要求的三项诊断:
  A. 截断统计复核 (任一次截断/末次/未知状态)
  B. 直接比较 (Evo-S0, Opt-S0, Evo-Opt 题级 bootstrap CI)
  C. 截断改对上界 (Evo 全截断改对后仍差多少)
"""
import json, os, sys, math
from collections import defaultdict

ROOT = "/data/zhuldz/lunwen"
UE = f"{ROOT}/outputs/flash_thinking_study_20261216/unified_eval"
OFF = f"{ROOT}/outputs/flash_thinking_study_20261216/unified_eval_off"
META = json.load(open(f"{ROOT}/outputs/flash_thinking_study_20261216/meta_set.json"))
META_SET = set(META)

CONFIGS = []
for arm in ["S0", "SkillOpt", "Evolver"]:
    for b in ["16384", "32768", "65536"]:
        CONFIGS.append((arm, b, "ON", UE))
for arm in ["S0", "SkillOpt", "Evolver"]:
    CONFIGS.append((arm, "32768", "OFF", OFF))

def load_config(arm, budget, base):
    qfp = f"{base}/{arm}_{budget}.jsonl"
    sfp = f"{qfp}.samples.jsonl"
    questions = {}
    samples = defaultdict(list)
    for line in open(qfp):
        if line.strip():
            d = json.loads(line)
            questions[d["id"]] = d
    if os.path.exists(sfp):
        for line in open(sfp):
            if line.strip():
                d = json.loads(line)
                samples[d["id"]].append(d)
    return questions, samples

def load_all():
    data = {}
    for arm, budget, mode, base in CONFIGS:
        key = (arm, budget, mode)
        q, s = load_config(arm, budget, base)
        data[key] = {"q": q, "s": s}
    return data

DATA = load_all()

# ── 验证数据完整性 ──
print("=" * 70)
print("数据完整性检查")
print("=" * 70)
for key in [(a, b, m) for a, b, m, _ in CONFIGS]:
    d = DATA[key]
    nq = len(d["q"])
    ns = sum(len(v) for v in d["s"].values())
    print(f"  {key[0]:9s} {key[1]:6s} {key[2]:3s}: q={nq} samples={ns}")

# ── 诊断 A: 截断统计复核 (从 samples.jsonl 重建) ──
print("\n" + "=" * 70)
print("诊断 A: 截断统计复核 (从 samples.jsonl 重建, 修正末次覆盖 bug)")
print("=" * 70)
print(f"{'配置':30s} {'题级bool':>10s} {'任一次截断':>12s} {'末次截断':>10s} {'未知':>6s} {'截断样本数':>12s}")
print("-" * 80)
for arm, budget, mode, base in CONFIGS:
    key = (arm, budget, mode)
    d = DATA[key]
    q = d["q"]; s = d["s"]
    # 题级 bool (旧, 末次覆盖)
    q_trunc_bool = sum(1 for r in q.values() if r["truncated"])
    # 从 samples 重建
    n_any = 0  # 任一次截断的题数
    n_last = 0  # 末次截断的题数
    n_unknown = 0  # 无 samples 的题数
    n_trunc_samples = 0  # 截断的样本总数
    for qid, qlist in s.items():
        if not qlist:
            n_unknown += 1
            continue
        trunc_flags = [x.get("finish_reason") == "length" for x in qlist]
        if any(trunc_flags):
            n_any += 1
        if trunc_flags[-1]:
            n_last += 1
        n_trunc_samples += sum(trunc_flags)
    # 题级 bool 与 samples 末次对照
    label = f"{arm}@{budget} {mode}"
    print(f"  {label:28s} {q_trunc_bool:8d}/{len(q):2d} {n_any:8d}/{len(q):2d}   {n_last:6d}/{len(q):2d}  {n_unknown:4d}    {n_trunc_samples:8d}/318")

# ── 诊断 B: 直接比较 (题级 bootstrap CI) ──
print("\n" + "=" * 70)
print("诊断 B: 直接配对比较 (题级 bootstrap, 修正区间拼接 bug)")
print("=" * 70)

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    """题级 delta bootstrap CI. deltas 是逐题 pass_rate 差."""
    import random
    rng = random.Random(seed)
    n = len(deltas)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    mean = sum(deltas) / n
    boots = []
    for _ in range(n_boot):
        s = sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean, lo, hi

def paired_delta(data, k1, k2):
    """逐题 pass_rate(k1) - pass_rate(k2), 仅共同题."""
    q1 = data[k1]["q"]; q2 = data[k2]["q"]
    common = set(q1.keys()) & set(q2.keys())
    deltas = [q1[i]["pass_rate"] - q2[i]["pass_rate"] for i in common]
    return deltas, common

print(f"\n{'比较':28s} {'N':>4s} {'Δmean':>8s} {'CI_lo':>8s} {'CI_hi':>8s} {'正确次数':>10s} {'pp':>8s}")
print("-" * 80)
# 32K ON 三臂两两
for (a, b, label) in [
    (("SkillOpt", "32768", "ON"), ("S0", "32768", "ON"), "Opt-S0 32K ON"),
    (("Evolver", "32768", "ON"), ("S0", "32768", "ON"), "Evo-S0 32K ON"),
    (("Evolver", "32768", "ON"), ("SkillOpt", "32768", "ON"), "Evo-Opt 32K ON"),
    (("SkillOpt", "16384", "ON"), ("S0", "16384", "ON"), "Opt-S0 16K ON"),
    (("Evolver", "16384", "ON"), ("S0", "16384", "ON"), "Evo-S0 16K ON"),
    (("Evolver", "16384", "ON"), ("SkillOpt", "16384", "ON"), "Evo-Opt 16K ON"),
    (("SkillOpt", "65536", "ON"), ("S0", "65536", "ON"), "Opt-S0 64K ON"),
    (("Evolver", "65536", "ON"), ("S0", "65536", "ON"), "Evo-S0 64K ON"),
    (("Evolver", "65536", "ON"), ("SkillOpt", "65536", "ON"), "Evo-Opt 64K ON"),
    (("SkillOpt", "32768", "OFF"), ("S0", "32768", "OFF"), "Opt-S0 32K OFF"),
    (("Evolver", "32768", "OFF"), ("S0", "32768", "OFF"), "Evo-S0 32K OFF"),
    (("Evolver", "32768", "OFF"), ("SkillOpt", "32768", "OFF"), "Evo-Opt 32K OFF"),
]:
    deltas, common = paired_delta(DATA, a, b)
    mean, lo, hi = bootstrap_ci(deltas)
    # 整数正确次数
    n1 = sum(DATA[a]["q"][i]["n_pass"] for i in common)
    n2 = sum(DATA[b]["q"][i]["n_pass"] for i in common)
    print(f"  {label:26s} {len(common):4d} {mean:+.4f} {lo:+.4f} {hi:+.4f}  {n1:4d}-{n2:4d}  {mean*100:+.2f}pp")

# ── Thinking 交互 (四臂同题) ──
print("\n--- Thinking 交互 (ON-OFF, 题级) ---")
print(f"{'方法':28s} {'(ON-S0on)-(OFF-S0off)':>26s} {'Δmean':>8s} {'CI':>16s}")
print("-" * 80)
for arm in ["SkillOpt", "Evolver"]:
    on = (arm, "32768", "ON")
    off = (arm, "32768", "OFF")
    s0on = ("S0", "32768", "ON")
    s0off = ("S0", "32768", "OFF")
    q_on = DATA[on]["q"]; q_off = DATA[off]["q"]
    q_s0on = DATA[s0on]["q"]; q_s0off = DATA[s0off]["q"]
    common = set(q_on) & set(q_off) & set(q_s0on) & set(q_s0off)
    # 交互项 = (arm_on - s0_on) - (arm_off - s0_off) 逐题
    deltas = [(q_on[i]["pass_rate"] - q_s0on[i]["pass_rate"]) -
              (q_off[i]["pass_rate"] - q_s0off[i]["pass_rate"]) for i in common]
    mean, lo, hi = bootstrap_ci(deltas)
    # 简单 ON-OFF
    deltas_simple = [q_on[i]["pass_rate"] - q_off[i]["pass_rate"] for i in common]
    m2, lo2, hi2 = bootstrap_ci(deltas_simple)
    print(f"  {arm:26s} 交互: {mean:+.4f} [{lo:+.4f},{hi:+.4f}]  简单ON-OFF: {m2:+.4f} [{lo2:+.4f},{hi2:+.4f}]")

# S0 ON-OFF
s0on = ("S0", "32768", "ON"); s0off = ("S0", "32768", "OFF")
common = set(DATA[s0on]["q"]) & set(DATA[s0off]["q"])
deltas = [DATA[s0on]["q"][i]["pass_rate"] - DATA[s0off]["q"][i]["pass_rate"] for i in common]
mean, lo, hi = bootstrap_ci(deltas)
n_on = sum(DATA[s0on]["q"][i]["n_pass"] for i in common)
n_off = sum(DATA[s0off]["q"][i]["n_pass"] for i in common)
print(f"  S0            ON-OFF: {mean:+.4f} [{lo:+.4f},{hi:+.4f}]  正确 {n_on}-{n_off}")

# ── 诊断 C: 截断改对上界 ──
print("\n" + "=" * 70)
print("诊断 C: 截断改对上界 (Evo 全截断样本改对后仍差 Opt 多少)")
print("=" * 70)
print("  假设: Evolver 所有截断样本 (finish=length) 全部改对, 其他不变")
print(f"{'配置':28s} {'Evo截断样本':>12s} {'Evo正确':>8s} {'改对后':>8s} {'Opt正确':>8s} {'改对后仍差':>12s}")
print("-" * 80)
for budget, mode in [("16384", "ON"), ("32768", "ON"), ("65536", "ON"), ("32768", "OFF")]:
    evo = ("Evolver", budget, mode)
    opt = ("SkillOpt", budget, mode)
    d_e = DATA[evo]; d_o = DATA[opt]
    common = set(d_e["q"]) & set(d_o["q"])
    evo_pass = sum(d_e["q"][i]["n_pass"] for i in common)
    opt_pass = sum(d_o["q"][i]["n_pass"] for i in common)
    # Evo 截断样本数 (从 samples 重建)
    evo_trunc_samples = 0
    for qid in common:
        for s in d_e["s"].get(qid, []):
            if s.get("finish_reason") == "length":
                evo_trunc_samples += 1
    evo_after = evo_pass + evo_trunc_samples  # 假设全改对
    label = f"Evo@{budget} {mode}"
    print(f"  {label:26s} {evo_trunc_samples:10d}/318 {evo_pass:6d}/318 {evo_after:6d}/318 {opt_pass:6d}/318 {evo_after-opt_pass:+8d}/318")

print("\n" + "=" * 70)
print("诊断 D: Meta46 / 普通60 分层 (整数计数, 修正 NonMeta 均值 bug)")
print("=" * 70)
print(f"{'配置':28s} {'全体正确':>10s} {'Meta正确/138':>14s} {'普通正确/180':>14s} {'全体pp':>8s}")
print("-" * 80)
for arm, budget, mode, base in CONFIGS:
    key = (arm, budget, mode)
    q = DATA[key]["q"]
    all_ids = list(q.keys())
    meta_ids = [i for i in all_ids if i in META_SET]
    nonmeta_ids = [i for i in all_ids if i not in META_SET]
    n_all = sum(q[i]["n_pass"] for i in all_ids)
    n_meta = sum(q[i]["n_pass"] for i in meta_ids)
    n_non = sum(q[i]["n_pass"] for i in nonmeta_ids)
    label = f"{arm}@{budget} {mode}"
    print(f"  {label:26s} {n_all:6d}/318   {n_meta:6d}/{len(meta_ids)*3}     {n_non:6d}/{len(nonmeta_ids)*3}    {n_all/318*100:.2f}pp")

print("\n[完成] 所有诊断基于 samples.jsonl 重建, 修正了评审指出的 3 个统计 bug")
