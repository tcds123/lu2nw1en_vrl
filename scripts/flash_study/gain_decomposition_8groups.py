#!/usr/bin/env python3 -I
"""
三臂收益分解 — 8 组完整对照表 (2026-12-23)
分解口径 (按题级截断状态四分组, 互斥完备, 和=总提升):
  T→N: S0截断→opt非截断  (截断解除正向)
  N→T: S0非截断→opt截断  (截断引入负向)
  T→T: 均截断            (无截断状态变化)
  N→N: 均未截断          (纯能力提升)
  截断相关收益 = T→N + N→T
  能力提升收益 = T→T + N→N   (含 Meta-option 等自主发现的有效规律, 不扣除)
bootstrap 以题为单位, n_boot=10000, seed=42; 每次重采样内分量和=总提升.
"""
import json, random
from collections import defaultdict

UE = "outputs/flash_thinking_study_20261216/unified_eval"
OFF = "outputs/flash_thinking_study_20261216/unified_eval_off"

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def imap(rows):
    return {r["id"]: r for r in rows}

N_BOOT = 10000

def bootstrap_components(pairs):
    """pairs: list of (delta, group) tuples. group in {TN,NT,TT,NN}.
    Returns per-component (mean, lo, hi, n) and total (mean, lo, hi)."""
    n = len(pairs)
    groups = ["TN", "NT", "TT", "NN"]
    # 真实分量: C_g = sum(delta for g)/n
    comp_sum = defaultdict(float)
    comp_n = defaultdict(int)
    for d, g in pairs:
        comp_sum[g] += d
        comp_n[g] += 1
    comp_mean = {g: comp_sum[g] / n for g in groups}
    total = sum(comp_mean.values())

    rng = random.Random(42)
    boot_comps = defaultdict(list)
    boot_total = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        bc = defaultdict(float)
        for i in idx:
            d, g = pairs[i]
            bc[g] += d
        for g in groups:
            boot_comps[g].append(bc[g] / n)
        boot_total.append(sum(bc[g] / n for g in groups))
    out = {}
    for g in groups:
        bs = sorted(boot_comps[g])
        out[g] = (comp_mean[g], bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT)], comp_n[g])
    bt = sorted(boot_total)
    return out, (total, bt[int(0.025 * N_BOOT)], bt[int(0.975 * N_BOOT)])


GROUP_LABEL = {
    "TN": "T→N(截断解除)",
    "NT": "N→T(截断引入)",
    "TT": "T→T(均截断)",
    "NN": "N→N(均未截断)",
}

# 8 组对照
PAIRS_DEF = [
    ("16K ON", "SkillOpt", 16384, "ON"),
    ("16K ON", "Evolver",  16384, "ON"),
    ("32K ON", "SkillOpt", 32768, "ON"),
    ("32K ON", "Evolver",  32768, "ON"),
    ("64K ON", "SkillOpt", 65536, "ON"),
    ("64K ON", "Evolver",  65536, "ON"),
    ("32K OFF","SkillOpt", 32768, "OFF"),
    ("32K OFF","Evolver",  32768, "OFF"),
]

def get_cfg(arm, budget, mode):
    if mode == "ON":
        return load(f"{UE}/{arm}_{budget}.jsonl"), load(f"{UE}/{arm}_{budget}.jsonl.samples.jsonl")
    else:
        return load(f"{OFF}/{arm}_{budget}.jsonl"), load(f"{OFF}/{arm}_{budget}.jsonl.samples.jsonl")

# ── 计算截断率与Token ──
def trunc_token_stats(items, samples):
    n_items = len(items)
    n_trunc_items = sum(1 for it in items if it.get("truncated"))
    n_samples = len(samples)
    n_trunc_samples = sum(1 for s in samples if s.get("truncated"))
    # token: item级 n_completion_tokens (跨3样本求和), 取每题均值
    ct = [it.get("n_completion_tokens", 0) or 0 for it in items]
    rc = [it.get("n_reason_chars", 0) or 0 for it in items]
    mean_ct = sum(ct) / n_items if n_items else 0
    mean_rc = sum(rc) / n_items if n_items else 0
    return {
        "item_trunc": n_trunc_items / n_items if n_items else 0,
        "sample_trunc": n_trunc_samples / n_samples if n_samples else 0,
        "mean_completion_tokens": mean_ct,
        "mean_reason_chars": mean_rc,
    }

print("=" * 110)
print("三臂收益分解 — 8 组完整对照表 (题级截断状态四分组, 分量和=总提升)")
print("=" * 110)

rows_out = []
for budget_label, arm, budget, mode in PAIRS_DEF:
    s0_items, s0_samples = get_cfg("S0", budget, mode)
    opt_items, opt_samples = get_cfg(arm, budget, mode)
    s0_map = imap(s0_items)
    opt_map = imap(opt_items)
    common = sorted(set(s0_map) & set(opt_map))

    pairs = []
    for q in common:
        s0i, opti = s0_map[q], opt_map[q]
        s0t = s0i.get("truncated", False)
        optt = opti.get("truncated", False)
        d = opti["pass_rate"] - s0i["pass_rate"]
        if s0t and not optt:
            g = "TN"
        elif not s0t and optt:
            g = "NT"
        elif s0t and optt:
            g = "TT"
        else:
            g = "NN"
        pairs.append((d, g))

    comps, total = bootstrap_components(pairs)

    s0_acc = sum(s0_map[q]["pass_rate"] for q in common) / len(common)
    opt_acc = sum(opt_map[q]["pass_rate"] for q in common) / len(common)

    s0_st = trunc_token_stats(s0_items, s0_samples)
    opt_st = trunc_token_stats(opt_items, opt_samples)

    # 截断相关 = TN + NT; 能力提升 = TT + NN
    trunc_gain = comps["TN"][0] + comps["NT"][0]
    cap_gain = comps["TT"][0] + comps["NN"][0]

    rows_out.append({
        "budget": budget_label, "arm": arm,
        "s0_acc": s0_acc, "opt_acc": opt_acc, "total": total[0],
        "comps": comps, "total_ci": (total[1], total[2]),
        "trunc_gain": trunc_gain, "cap_gain": cap_gain,
        "s0_st": s0_st, "opt_st": opt_st, "n": len(common),
    })

# ── 打印主表 ──
print(f"\n{'预算':<9}{'方法':<10}{'S₀准确率':>10}{'优化后':>10}{'总提升':>11}{'截断相关':>11}{'能力提升':>11}")
print("-" * 82)
for r in rows_out:
    print(f"{r['budget']:<9}{r['arm']:<10}{r['s0_acc']*100:>9.1f}%{r['opt_acc']*100:>9.1f}%"
          f"{r['total']*100:>+10.2f}pp{r['trunc_gain']*100:>+10.2f}pp{r['cap_gain']*100:>+10.2f}pp")

# ── 打印分量明细 + CI ──
print("\n" + "=" * 110)
print("分量明细 (Δpp, bootstrap 95% CI, 题数)")
print("=" * 110)
for r in rows_out:
    c = r["comps"]
    print(f"\n■ {r['budget']} / {r['arm']} vs S₀ (n={r['n']})")
    print(f"  总提升:         {r['total']*100:+.2f}pp  CI[{r['total_ci'][0]*100:+.2f},{r['total_ci'][1]*100:+.2f}]")
    for g in ["TN", "NT", "TT", "NN"]:
        m, lo, hi, ng = c[g]
        prop = (m / r["total"] * 100) if abs(r["total"]) > 1e-9 else float('nan')
        print(f"  {GROUP_LABEL[g]:<16} {m*100:+.2f}pp  CI[{lo*100:+.2f},{hi*100:+.2f}]  n={ng:<3} 占总{prop:>+6.1f}%")
    tg = r["trunc_gain"]; cg = r["cap_gain"]
    tgp = (tg / r["total"] * 100) if abs(r["total"]) > 1e-9 else float('nan')
    cgp = (cg / r["total"] * 100) if abs(r["total"]) > 1e-9 else float('nan')
    print(f"  ── 截断相关合计  {tg*100:+.2f}pp  占总{tgp:>+6.1f}%")
    print(f"  ── 能力提升合计  {cg*100:+.2f}pp  占总{cgp:>+6.1f}%")
    # 校验和
    check = sum(c[g][0] for g in ["TN","NT","TT","NN"])
    assert abs(check - r["total"]) < 1e-9, f"分量和≠总提升: {check} vs {r['total']}"
    print(f"  ✓ 分量和={check*100:+.2f}pp = 总提升")

# ── 截断率与Token ──
print("\n" + "=" * 110)
print("截断率与 Token 消耗")
print("=" * 110)
print(f"\n{'配置':<9}{'臂':<10}{'题级截断':>9}{'样本级截断':>10}{'均completion_tok':>16}{'均reason_chars':>14}")
print("-" * 78)
# S0 各预算
for budget, mode in [(16384,"ON"),(32768,"ON"),(65536,"ON"),(32768,"OFF")]:
    bl = f"{budget//1024}K {'ON' if mode=='ON' else 'OFF'}"
    it, sm = get_cfg("S0", budget, mode)
    st = trunc_token_stats(it, sm)
    print(f"{bl:<9}{'S₀':<10}{st['item_trunc']*100:>7.1f}%{st['sample_trunc']*100:>9.1f}%{st['mean_completion_tokens']:>15.0f}{st['mean_reason_chars']:>13.0f}")
    for arm in ["SkillOpt","Evolver"]:
        it, sm = get_cfg(arm, budget, mode)
        st = trunc_token_stats(it, sm)
        print(f"{bl:<9}{arm:<10}{st['item_trunc']*100:>7.1f}%{st['sample_trunc']*100:>9.1f}%{st['mean_completion_tokens']:>15.0f}{st['mean_reason_chars']:>13.0f}")

print("\n✅ 8组收益分解完成 (分量和=总提升 已校验)")
