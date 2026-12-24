#!/usr/bin/env python3 -I
"""
SkillOpt 性能收益与截断机制审计 (2026-12-23)
§1 截断比例复核: 逐样本/逐题截断率, 截断vs非截断正确率, 重试覆盖
§2 收益来源分解: 截断变化, 错转对/对转错, 非截断题差距, Meta/NonMeta分解
§3 统计: bootstrap CI
"""
import json, os, random
from collections import defaultdict, Counter

UE = "outputs/flash_thinking_study_20261216/unified_eval"
OFF = "outputs/flash_thinking_study_20261216/unified_eval_off"

def load_samples(path):
    """加载逐样本记录"""
    rows = []
    for l in open(path):
        if l.strip():
            rows.append(json.loads(l))
    return rows

def load_items(path):
    """加载逐题记录"""
    rows = []
    for l in open(path):
        if l.strip():
            rows.append(json.loads(l))
    return rows

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    n = len(deltas)
    if n == 0: return 0, 0, 0, 0
    mean = sum(deltas)/n
    rng = random.Random(seed)
    boots = [sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(n_boot)]
    boots.sort()
    return mean, boots[int(0.025*n_boot)], boots[int(0.975*n_boot)], n

# Meta set: 从 meta_set.json 加载 (由 tf_global_v2_math.meta_qid_set 生成)
META_PATH = "outputs/flash_thinking_study_20261216/meta_set.json"
meta_set = set()
if os.path.exists(META_PATH):
    meta_set = set(json.load(open(META_PATH)))
print(f"Meta题数: {len(meta_set)}/106 (from meta_set.json)")

# ── 加载所有数据 ──
configs = {}
for arm in ["S0", "SkillOpt", "Evolver"]:
    for b in [16384, 32768, 65536]:
        key = f"{arm}_{b}_ON"
        configs[key] = {
            "items": load_items(f"{UE}/{arm}_{b}.jsonl"),
            "samples": load_samples(f"{UE}/{arm}_{b}.jsonl.samples.jsonl"),
        }
    key = f"{arm}_32768_OFF"
    configs[key] = {
        "items": load_items(f"{OFF}/{arm}_32768.jsonl"),
        "samples": load_samples(f"{OFF}/{arm}_32768.jsonl.samples.jsonl"),
    }

# 构建 meta_set (已在上方加载)

# ── §1 截断比例复核 ──
print("\n" + "="*80)
print("§1 截断比例复核 (逐样本/逐题/截断正确率)")
print("="*80)
print(f"{'配置':<20} {'样本级截断':>12} {'题目级截断':>12} {'截断正确率':>12} {'非截断正确率':>14}")
print("-"*80)

trunc_stats = {}
for key in sorted(configs.keys()):
    cfg = configs[key]
    samples = cfg["samples"]
    items = cfg["items"]

    n_samples = len(samples)
    n_trunc_samples = sum(1 for s in samples if s.get("truncated"))
    sample_trunc_rate = n_trunc_samples / n_samples if n_samples else 0

    n_items = len(items)
    n_trunc_items = sum(1 for it in items if it.get("truncated"))
    item_trunc_rate = n_trunc_items / n_items if n_items else 0

    # 截断样本正确率 vs 非截断
    trunc_em = [s["em"] for s in samples if s.get("truncated")]
    nontrunc_em = [s["em"] for s in samples if not s.get("truncated")]
    trunc_acc = sum(trunc_em)/len(trunc_em) if trunc_em else 0
    nontrunc_acc = sum(nontrunc_em)/len(nontrunc_em) if nontrunc_em else 0

    trunc_stats[key] = {
        "sample_trunc_rate": sample_trunc_rate,
        "item_trunc_rate": item_trunc_rate,
        "trunc_acc": trunc_acc,
        "nontrunc_acc": nontrunc_acc,
        "n_trunc_samples": n_trunc_samples,
        "n_samples": n_samples,
    }
    print(f"{key:<20} {sample_trunc_rate:>11.1%} {item_trunc_rate:>11.1%} {trunc_acc:>11.1%} {nontrunc_acc:>13.1%}")

# ── §1b finish_reason 分布 ──
print("\n§1b finish_reason 分布 (逐样本):")
for key in ["S0_32768_ON", "SkillOpt_32768_ON", "Evolver_32768_ON"]:
    samples = configs[key]["samples"]
    fr = Counter(s.get("finish_reason", "") for s in samples)
    print(f"  {key}: {dict(fr)}")

# ── §1c 重试覆盖检查 ──
print("\n§1c 重试覆盖 (每题样本数是否=3):")
for key in ["S0_32768_ON", "SkillOpt_32768_ON", "Evolver_32768_ON"]:
    items = configs[key]["items"]
    samples = configs[key]["samples"]
    by_id = defaultdict(int)
    for s in samples:
        by_id[s["id"]] += 1
    counts = list(by_id.values())
    print(f"  {key}: 题数={len(items)}, 样本数={len(samples)}, 每题样本数: min={min(counts)} max={max(counts)} (应=3)")
    # 检查是否有题缺样本
    missing = [qid for qid in set(it["id"] for it in items) if by_id.get(qid,0) < 3]
    if missing:
        print(f"    ⚠️ {len(missing)}题样本不足3: {missing[:5]}")

# ── §2 收益来源分解 ──
print("\n" + "="*80)
print("§2 SkillOpt/Evolver 收益来源分解 (@32K ON, 配对比较 vs S₀)")
print("="*80)

def item_map(items):
    return {it["id"]: it for it in items}

def sample_map(samples):
    """按 (id, sample_idx) 索引"""
    return {(s["id"], s["sample_idx"]): s for s in samples}

s0_items = item_map(configs["S0_32768_ON"]["items"])
s0_samples = sample_map(configs["S0_32768_ON"]["samples"])

for arm in ["SkillOpt", "Evolver"]:
    arm_items = item_map(configs[f"{arm}_32768_ON"]["items"])
    arm_samples = sample_map(configs[f"{arm}_32768_ON"]["samples"])

    common_ids = sorted(set(s0_items) & set(arm_items))
    print(f"\n--- {arm} vs S₀ @32K ON (n={len(common_ids)}配对) ---")

    # 逐题: 截断状态变化
    trunc_to_nontrunc = 0  # S0截断→arm非截断
    nontrunc_to_trunc = 0  # S0非截断→arm截断
    both_trunc = 0
    both_nontrunc = 0

    # 逐题: 错转对/对转错
    wrong_to_right = 0
    right_to_wrong = 0
    both_right = 0
    both_wrong = 0

    # 分组正确率
    s0_trunc_correct = 0; arm_trunc_correct = 0
    s0_nontrunc_correct = 0; arm_nontrunc_correct = 0

    # 配对delta (全题/截断变化组/均非截断组/Meta/NonMeta)
    all_deltas = []
    trunc_changed_deltas = []  # 截断状态发生变化的题
    both_nontrunc_deltas = []  # 两者均非截断的题
    meta_deltas = []
    nonmeta_deltas = []

    for qid in common_ids:
        s0_it = s0_items[qid]
        arm_it = arm_items[qid]
        s0_trunc = s0_it.get("truncated", False)
        arm_trunc = arm_it.get("truncated", False)
        s0_pr = s0_it["pass_rate"]
        arm_pr = arm_it["pass_rate"]
        delta = arm_pr - s0_pr
        all_deltas.append(delta)

        is_meta = qid in meta_set
        if is_meta:
            meta_deltas.append(delta)
        else:
            nonmeta_deltas.append(delta)

        # 截断状态变化
        if s0_trunc and not arm_trunc:
            trunc_to_nontrunc += 1
            trunc_changed_deltas.append(delta)
        elif not s0_trunc and arm_trunc:
            nontrunc_to_trunc += 1
            trunc_changed_deltas.append(delta)
        elif s0_trunc and arm_trunc:
            both_trunc += 1
        else:
            both_nontrunc += 1
            both_nontrunc_deltas.append(delta)

        # 错转对/对转错 (题目级 pass_rate>=1 为"对")
        s0_right = s0_pr >= 1
        arm_right = arm_pr >= 1
        if not s0_right and arm_right:
            wrong_to_right += 1
        elif s0_right and not arm_right:
            right_to_wrong += 1
        elif s0_right and arm_right:
            both_right += 1
        else:
            both_wrong += 1

    # CI
    m_all, lo_all, hi_all, n_all = bootstrap_ci(all_deltas)
    m_trunc, lo_trunc, hi_trunc, n_trunc = bootstrap_ci(trunc_changed_deltas)
    m_nontrunc, lo_nontrunc, hi_nontrunc, n_nontrunc = bootstrap_ci(both_nontrunc_deltas)
    m_meta, lo_meta, hi_meta, n_meta = bootstrap_ci(meta_deltas)
    m_nonmeta, lo_nonmeta, hi_nonmeta, n_nonmeta = bootstrap_ci(nonmeta_deltas)

    print(f"  截断状态变化: S0截断→{arm}非截断={trunc_to_nontrunc}, S0非截断→{arm}截断={nontrunc_to_trunc}, 均截断={both_trunc}, 均非截断={both_nontrunc}")
    print(f"  错转对/对转错: 错→对={wrong_to_right}, 对→错={right_to_wrong}, 均对={both_right}, 均错={both_wrong}")
    print(f"  收益分解 (Δ pass_rate):")
    print(f"    全部题:        Δ={m_all:+.4f} CI=[{lo_all:+.4f},{hi_all:+.4f}] n={n_all}")
    print(f"    截断变化题:    Δ={m_trunc:+.4f} CI=[{lo_trunc:+.4f},{hi_trunc:+.4f}] n={n_trunc}")
    print(f"    均非截断题:    Δ={m_nontrunc:+.4f} CI=[{lo_nontrunc:+.4f},{hi_nontrunc:+.4f}] n={n_nontrunc}")
    print(f"    Meta题:        Δ={m_meta:+.4f} CI=[{lo_meta:+.4f},{hi_meta:+.4f}] n={n_meta}")
    print(f"    NonMeta题:     Δ={m_nontrunc:+.4f} CI=[{lo_nonmeta:+.4f},{hi_nonmeta:+.4f}] n={n_nonmeta}")

    # 截断减少能解释多少收益
    trunc_reduction = trunc_to_nontrunc - nontrunc_to_trunc
    # 截断变化题的收益占比
    trunc_gain = sum(trunc_changed_deltas) if trunc_changed_deltas else 0
    total_gain = sum(all_deltas)
    print(f"  截断净减少: {trunc_reduction}题")
    print(f"  截断变化题收益: {trunc_gain:+.3f} / 总收益: {total_gain:+.3f} = {trunc_gain/total_gain*100:.0f}%" if total_gain else "  (总收益=0)")

# ── §2b 64K下收益是否仍存在 ──
print("\n" + "="*80)
print("§2b 64K 较充足预算下 SkillOpt/Evolver 收益")
print("="*80)
s0_64 = item_map(configs["S0_65536_ON"]["items"])
for arm in ["SkillOpt", "Evolver"]:
    arm_64 = item_map(configs[f"{arm}_65536_ON"]["items"])
    common = sorted(set(s0_64) & set(arm_64))
    deltas = [arm_64[q]["pass_rate"] - s0_64[q]["pass_rate"] for q in common]
    m, lo, hi, n = bootstrap_ci(deltas)
    # 截断率对比
    s0_tr = sum(1 for q in common if s0_64[q].get("truncated"))
    arm_tr = sum(1 for q in common if arm_64[q].get("truncated"))
    print(f"  {arm}-S0@64K: Δ={m:+.4f} CI=[{lo:+.4f},{hi:+.4f}] n={n}  截断: S0={s0_tr}→{arm}={arm_tr}")

# ── §2c Meta/NonMeta 截断变化 ──
print("\n" + "="*80)
print("§2c Meta vs NonMeta 截断率与收益 (@32K ON)")
print("="*80)
for arm in ["S0", "SkillOpt", "Evolver"]:
    items = configs[f"{arm}_32768_ON"]["items"]
    meta_trunc = sum(1 for it in items if it["id"] in meta_set and it.get("truncated"))
    meta_total = sum(1 for it in items if it["id"] in meta_set)
    nonmeta_trunc = sum(1 for it in items if it["id"] not in meta_set and it.get("truncated"))
    nonmeta_total = sum(1 for it in items if it["id"] not in meta_set)
    meta_acc = sum(it["pass_rate"] for it in items if it["id"] in meta_set)/meta_total if meta_total else 0
    nonmeta_acc = sum(it["pass_rate"] for it in items if it["id"] not in meta_set)/nonmeta_total if nonmeta_total else 0
    print(f"  {arm:<10}: Meta截断={meta_trunc}/{meta_total}({meta_trunc/meta_total*100:.0f}%) acc={meta_acc:.3f} | NonMeta截断={nonmeta_trunc}/{nonmeta_total}({nonmeta_trunc/nonmeta_total*100:.0f}%) acc={nonmeta_acc:.3f}")

print("\n✅ 审计完成")
