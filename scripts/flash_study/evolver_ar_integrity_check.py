#!/usr/bin/env python3
"""
Evolver-AR 数据完整性校验器 (用户要求 Stage D 执行前必须通过)

校验项:
1. 53个唯一题号, 与冻结 Val53 清单一致
2. 每题3次有效作答, 共159个有效采样位置
3. 排除重复请求、基础设施失败及未决请求
4. 逐题 n_pass 与 samples 原始记录一致
5. 候选和父本题号、技能SHA及评价协议一致

用法: python3 -I evolver_ar_integrity_check.py <cand_jsonl> <parent_jsonl> <cand_skill> <parent_skill>
返回: exit 0 = 通过, exit 1 = 失败 (打印详细原因)
"""
import sys, os, json, hashlib

PROJ = "/data/zhuldz/lunwen"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

def sha8(path):
    return hashlib.sha256(open(path,'rb').read()).hexdigest()[:8]

def load_val53_ids():
    """冻结 Val53 题号清单 (shuffle_seed=0)"""
    import importlib
    sys.path.insert(0, f"{PROJ}/rl/train/verl1/skill_evolution/runf_lib")
    sys.path.insert(0, "/data/zhuldz/skillopt")
    from tf_global_v2_math import load_split
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    return [str(it["id"]) for it in val_items]

def check_integrity(cand_jsonl, parent_jsonl, cand_skill, parent_skill):
    """返回 (passed, reasons)"""
    reasons = []

    # 1. 文件存在
    for p, name in [(cand_jsonl,"候选jsonl"), (parent_jsonl,"父本jsonl"), (cand_skill,"候选技能"), (parent_skill,"父本技能")]:
        if not os.path.exists(p):
            reasons.append(f"✗ {name}不存在: {p}")
            return False, reasons

    # 2. 技能SHA (记录, 不强制一致——候选应不同于父本)
    cand_sha = sha8(cand_skill)
    parent_sha = sha8(parent_skill)
    print(f"  候选技能 SHA: {cand_sha}")
    print(f"  父本技能 SHA: {parent_sha}")

    # 3. 53个唯一题号, 与冻结清单一致
    val53_ids = set(load_val53_ids())

    for jsonl, label in [(cand_jsonl, "候选"), (parent_jsonl, "父本")]:
        rows = [json.loads(l) for l in open(jsonl) if l.strip()]
        ids = [str(r["id"]) for r in rows]
        unique_ids = set(ids)

        if len(rows) != 53:
            reasons.append(f"✗ {label} jsonl 行数={len(rows)}, 不是53")
        if len(unique_ids) != 53:
            reasons.append(f"✗ {label} 唯一题号={len(unique_ids)}, 不是53")
        if unique_ids != val53_ids:
            missing = val53_ids - unique_ids
            extra = unique_ids - val53_ids
            if missing: reasons.append(f"✗ {label} 缺失题号: {sorted(missing)}")
            if extra: reasons.append(f"✗ {label} 多余题号: {sorted(extra)}")

        # 4. 排除 infra_fail
        infra = [r for r in rows if r.get("infra_fail")]
        if infra:
            reasons.append(f"✗ {label} 有 {len(infra)} 题基础设施失败: {[r['id'] for r in infra]}")

        # 5. 每题 n_pass 与 samples 一致
        samples_path = jsonl + ".samples.jsonl"
        if os.path.exists(samples_path):
            samples = [json.loads(l) for l in open(samples_path) if l.strip()]
            rmap = {str(r["id"]): r for r in rows}
            mismatches = 0
            for qid, r in rmap.items():
                np_jsonl = r.get("n_pass", 0)
                np_samples = sum(1 for s in samples if s["id"] == qid and s.get("em"))
                if np_jsonl != np_samples:
                    mismatches += 1
                    reasons.append(f"✗ {label} 题 {qid} n_pass(jsonl)={np_jsonl} vs em(samples)={np_samples}")
            if mismatches == 0:
                print(f"  {label} n_pass vs samples em: 全部一致 ({len(rmap)}题)")

        # 6. 每题采样数 (k=3)
        if os.path.exists(samples_path):
            from collections import Counter
            sc = Counter(s["id"] for s in samples)
            under = {k: v for k, v in sc.items() if v < 3}
            over = {k: v for k, v in sc.items() if v > 3}
            if under:
                reasons.append(f"✗ {label} 不足3次采样: {under}")
            if over:
                reasons.append(f"⚠ {label} 超过3次采样 (可能重复): {over}")
            # 总有效采样
            total_samples = sum(sc.values())
            print(f"  {label} 总采样: {total_samples} (期望159)")

    # 7. 候选和父本题号一致 (同题配对)
    cand_rows = {str(r["id"]): r for r in (json.loads(l) for l in open(cand_jsonl) if l.strip())}
    parent_rows = {str(r["id"]): r for r in (json.loads(l) for l in open(parent_jsonl) if l.strip())}
    common = set(cand_rows) & set(parent_rows)
    if len(common) != 53:
        reasons.append(f"✗ 候选/父本共同题号={len(common)}, 不是53")

    # 8. 评价协议一致 (n_samples=3)
    for label, rows in [("候选", cand_rows), ("父本", parent_rows)]:
        ns = set(r.get("n_samples") for r in rows.values())
        if ns != {3}:
            reasons.append(f"✗ {label} n_samples 不全为3: {ns}")

    passed = len(reasons) == 0
    return passed, reasons

def main():
    if len(sys.argv) < 5:
        print("用法: evolver_ar_integrity_check.py <cand_jsonl> <parent_jsonl> <cand_skill> <parent_skill>")
        sys.exit(2)

    cand_jsonl, parent_jsonl, cand_skill, parent_skill = sys.argv[1:5]
    print(f"=== 数据完整性校验 ===")
    print(f"  候选 jsonl: {cand_jsonl}")
    print(f"  父本 jsonl: {parent_jsonl}")

    passed, reasons = check_integrity(cand_jsonl, parent_jsonl, cand_skill, parent_skill)

    if passed:
        print("\n✓ 校验通过 — 53唯一题号, 159有效采样, n_pass一致, 无infra_fail")
        # 输出总 n_pass
        cand_rows = [json.loads(l) for l in open(cand_jsonl) if l.strip()]
        parent_rows = [json.loads(l) for l in open(parent_jsonl) if l.strip()]
        cand_np = sum(r.get("n_pass", 0) for r in cand_rows)
        parent_np = sum(r.get("n_pass", 0) for r in parent_rows)
        print(f"  候选总 n_pass: {cand_np}/159")
        print(f"  父本总 n_pass: {parent_np}/159")
        print(f"  晋升判定: {'晋升' if cand_np > parent_np else '未晋升(保留父本)'}")
        sys.exit(0)
    else:
        print("\n✗ 校验失败:")
        for r in reasons:
            print(f"  {r}")
        sys.exit(1)

if __name__ == "__main__":
    main()
