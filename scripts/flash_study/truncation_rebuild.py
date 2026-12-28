#!/usr/bin/env python3
"""
截断统计彻底重建 — 从原始 samples.jsonl 逐题聚合。
按 106题×3采样位置重建, 不硬编码历史数字。
输出: 样本级截断数 / ≥1次截断题 / 3次全截断 / 末次采样截断 / 0-1-2-3分布 + 一致性校验。
"""
import json, os, sys, glob

B = "outputs/flash_thinking_study_20261216"

def trunc_rebuild(samples_path):
    if not os.path.exists(samples_path):
        return None
    samples = [json.loads(l) for l in open(samples_path) if l.strip()]
    by_id = {}
    for s in samples:
        q = str(s.get("id") or s.get("qid") or "")
        by_id.setdefault(q, []).append(s)
    n_items = len(by_id)
    n_samples = len(samples)
    sample_trunc = sum(1 for s in samples
                       if s.get("finish_reason") == "length" or s.get("truncated") is True)
    item_counts = {}
    for q, ss in by_id.items():
        item_counts[q] = sum(1 for s in ss
                             if s.get("finish_reason") == "length" or s.get("truncated") is True)
    at_least_once = sum(1 for c in item_counts.values() if c >= 1)
    all_three = sum(1 for c in item_counts.values() if c >= 3)
    last_sample_trunc = 0
    for q, ss in by_id.items():
        last = max(ss, key=lambda s: s.get("sample_idx", -1))
        if last.get("finish_reason") == "length" or last.get("truncated") is True:
            last_sample_trunc += 1
    dist = {0: 0, 1: 0, 2: 0, 3: 0}
    for c in item_counts.values():
        dist[c] = dist.get(c, 0) + 1
    # 一致性校验
    ok = at_least_once <= sample_trunc <= 3 * at_least_once
    return {
        "n_items": n_items, "n_samples": n_samples,
        "sample_trunc": sample_trunc,
        "item_at_least_once": at_least_once,
        "item_all_three": all_three,
        "last_sample_trunc": last_sample_trunc,
        "dist": dist, "consistent": ok,
    }

def main():
    out = {}
    configs = []
    for arm in ["S0", "SkillOpt", "Evolver"]:
        for b in [16384, 32768, 65536]:
            configs.append((f"{arm}_{b}_on", "unified_eval", arm, b))
    for arm in ["S0", "SkillOpt", "Evolver"]:
        configs.append((f"{arm}_32768_off", "unified_eval_off", arm, 32768))
    print(f"{'配置':<20} {'样本截断':>9} {'≥1次题':>7} {'3次全截断':>8} {'末次截断':>8} {'0/1/2/3分布':>16} {'一致':>4}")
    print("-" * 80)
    for name, subdir, arm, b in configs:
        p = f"{B}/{subdir}/{arm}_{b}.jsonl.samples.jsonl"
        r = trunc_rebuild(p)
        if r:
            d = r["dist"]
            ds = f"{d[0]}/{d[1]}/{d[2]}/{d[3]}"
            ck = "✓" if r["consistent"] else "✗"
            print(f"{name:<20} {r['sample_trunc']:>6}/{r['n_samples']:<3} {r['item_at_least_once']:>7} {r['item_all_three']:>8} {r['last_sample_trunc']:>8} {ds:>16} {ck:>4}")
            out[name] = r
        else:
            print(f"{name:<20} (无samples文件)")
    # 保存
    os.makedirs(f"{B}/truncation_rebuild", exist_ok=True)
    with open(f"{B}/truncation_rebuild/truncation_stats_rebuilt.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {B}/truncation_rebuild/truncation_stats_rebuilt.json")

if __name__ == "__main__":
    main()
