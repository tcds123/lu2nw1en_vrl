#!/usr/bin/env python3
"""P0-3 训练/验证数据扩容评估 (0 API, 只读, 不重切分).

回答四件事:
  1. split manifest 是否可信 (full split 与 capped split 的关系, 跨 split 重复)
  2. 扩容后 Evolver 的失败池能有多大 (用已有 S₀ 评测证据估计, 不跑新请求)
  3. 穷举口径下的请求量: 每 iter = n_train_fail*(g+2) + n_val, 以及门控噪声 sqrt(p(1-p)/n_val)
  4. 2:1:7 被截断的具体损失 (first-80 文件序前缀 → 非随机抽样)

证据来源 (均为已有文件):
  - capped 与 full split items: /data/zhuldz/skillopt/data/appsplus_capped_seed42/{split}/items.json
    与 .../appsplus-skillopt-flash-20261111/train/_generated_splits/appsplus_2-1-7_seed42/{split}/items.json
  - Flash Train80 S₀ cache (27 道 fail): .../tf-appsplus-routing-formal-20261113/train_s0_cache.json
  - Flash Val100 S₀: .../appsplus-skillopt-flash-20261111-v2/train/selection_eval_baseline/results.json
  - Flash Test2765 S₀: .../phase3b-static-baseline-2765-20261120/run_20261120_030416_full/chunks/
输出: outputs/rq3/p0_3_expansion/expansion.json
"""
import collections
import glob
import json
import math
import os

ROOT = "/data/zhuldz/lunwen"
CAPPED = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
FULL = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/appsplus-skillopt-flash-20261111/"
                          "train/_generated_splits/appsplus_2-1-7_seed42")
CB = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline")
OUT = os.path.join(ROOT, "outputs/rq3/p0_3_expansion")


def load_items(base, split):
    d = json.load(open(os.path.join(base, split, "items.json"), encoding="utf-8"))
    return list(d.values()) if isinstance(d, dict) else d


def as_list(o):
    return list(o.values()) if isinstance(o, dict) else o


# ---------------------------------------------------------------- 1. manifest
def manifest_check():
    res = {}
    for sp in ("train", "val", "test"):
        full, cap = load_items(FULL, sp), load_items(CAPPED, sp)
        fi = [str(x["id"]) for x in full]
        ci = [str(x["id"]) for x in cap]
        res[sp] = {"full": len(full), "capped": len(cap),
                   "capped_is_prefix": fi[:len(ci)] == ci,
                   "capped_is_first_n_by_file_order": ci == fi[:len(ci)],
                   "capped_subset": set(ci) <= set(fi)}
    ids = {sp: set(str(x["id"]) for x in load_items(CAPPED, sp)) for sp in ("train", "val", "test")}
    ids_full = {sp: set(str(x["id"]) for x in load_items(FULL, sp)) for sp in ("train", "val", "test")}
    res["overlap_capped"] = {f"{a}-{b}": len(ids[a] & ids[b])
                             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    res["overlap_full"] = {f"{a}-{b}": len(ids_full[a] & ids_full[b])
                           for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    res["union_full"] = len(set().union(*ids_full.values()))
    manifest = json.load(open(os.path.join(CAPPED, "split_manifest.json"), encoding="utf-8"))
    res["capped_manifest"] = manifest
    res["full_manifest"] = json.load(open(os.path.join(FULL, "split_manifest.json"), encoding="utf-8"))
    return res


# ---------------------------------------------------------------- 2. 重复 / 污染
def dedup_audit():
    it = {sp: load_items(CAPPED, sp) for sp in ("train", "val", "test")}

    def toks(x):
        return frozenset(" ".join((x.get("question") or "").lower().split()).split())

    def jac(a, b):
        return len(a & b) / len(a | b) if (a | b) else 0.0

    def pairs(x):
        tc = x["test_code"]
        o = json.loads(tc) if isinstance(tc, str) else tc
        if isinstance(o, list):
            return o
        return [{"stdin": a, "stdout": b} for a, b in zip(o.get("stdin", []), o.get("stdout", []))]

    out = {"near_dup_jaccard_0.8": {}}
    tok = {sp: [toks(x) for x in it[sp]] for sp in it}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        hits = [(it[a][i]["id"], it[b][j]["id"])
                for i in range(len(tok[a])) for j in range(len(tok[b])) if jac(tok[a][i], tok[b][j]) >= 0.8]
        out["near_dup_jaccard_0.8"][f"{a}-{b}"] = {"n_pairs": len(hits), "pairs": hits[:30]}
    # prompt sample 泄漏: test pair 的 stdin 出现在题面 Sample Input 里
    leak = {}
    for sp in it:
        c = collections.Counter()
        for x in it[sp]:
            q = x.get("question") or ""
            ps = pairs(x)
            c["items"] += 1
            c["pairs"] += len(ps)
            for p in ps:
                s = p.get("stdin")
                if isinstance(s, str) and s.strip() and s.strip()[:30] in q:
                    c["pairs_in_prompt"] += 1
            if any(isinstance(p.get("stdin"), str) and p["stdin"].strip() and p["stdin"].strip()[:30] in q
                   for p in ps):
                c["items_with_prompt_sample"] += 1
        leak[sp] = dict(c)
    out["prompt_sample_leak"] = leak
    dup = collections.Counter(x["id"] for sp in it for x in it[sp])
    out["cross_split_duplicate_ids"] = [k for k, v in dup.items() if v > 1]
    return out


# ---------------------------------------------------------------- 3. 失败池容量
def fail_pool_evidence():
    tr = load_items(CAPPED, "train")
    cache = as_list(json.load(open(os.path.join(CB, "tf-appsplus-routing-formal-20261113/train_s0_cache.json"),
                                   encoding="utf-8")))
    recs = {str(r["id"]): r for r in cache}
    fails = [str(r["id"]) for r in cache if int(r.get("hard") or 0) == 0]
    order = [str(x["id"]) for x in tr]        # 生产顺序: train_all 文件序 (difficulty 全 interview → 稳定)
    first80 = order[:80]
    val100 = as_list(json.load(open(os.path.join(
        CB, "appsplus-skillopt-flash-20261111-v2/train/selection_eval_baseline/results.json"), encoding="utf-8")))
    test = {}
    for fp in sorted(glob.glob(os.path.join(CB, "phase3b-static-baseline-2765-20261120/"
                                                "run_20261120_030416_full/chunks/chunk_*.json"))):
        c = json.load(open(fp, encoding="utf-8"))
        test.update({str(k): v for k, v in (c.get("s0") or {}).items()})
    return {
        "train80": {"n": len(cache), "n_fail": len(fails), "fail_rate": round(len(fails) / max(1, len(cache)), 4),
                    "n_infra_fail": sum(1 for i in fails if recs[i].get("agent_ok") is not True),
                    "fail_ids": sorted(fails, key=int),
                    "fails_all_inside_first80": set(fails) <= set(first80),
                    "first80_equals_production_order": first80 == order[:80]},
        "val100": {"n": len(val100), "n_pass": sum(int(bool(r.get("hard"))) for r in val100),
                   "pass_rate": round(sum(int(bool(r.get("hard"))) for r in val100) / max(1, len(val100)), 4),
                   "n_infra": sum(1 for r in val100 if r.get("agent_ok") is not True)},
        "test2765_s0": {"n": len(test), "n_pass": sum(int(bool(r.get("hard"))) for r in test.values()),
                        "pass_rate": round(sum(int(bool(r.get("hard"))) for r in test.values()) / max(1, len(test)), 4),
                        "n_infra": sum(1 for r in test.values() if r.get("agent_ok") is not True)},
        "evidence_boundary": "train790/val395 无 S₀ 评测 → 扩容后的失败池规模只能估计, 不能声称确定",
    }


# ---------------------------------------------------------------- 4. 预算 / 门控噪声
def budget_model(n_train_fail, n_val, g=4, iters=3, per_iter_val=True):
    # g=4 / iters=3: 生产默认与 Arm1 实跑参数 (tf_run_log.json args); 每题 g 次 rewriter + g 次 B-eval
    # + 1 次 distill = g+2 次请求; val 门控每 iter 只调 S₀-fail 题 (≤ n_val 次)。
    per_iter = n_train_fail * (g + 2) + (n_val if per_iter_val else 0)
    return {"n_train_fail": n_train_fail, "n_val": n_val, "g": g,
            "calls_per_iter": per_iter, "calls_total": per_iter * iters + (0 if per_iter_val else n_val),
            "gate_sd": round(math.sqrt(0.25 / n_val), 4)}


def scenario_table(ev):
    p_fail = ev["train80"]["fail_rate"]
    scenarios = {
        "status_quo_train80_val100": (ev["train80"]["n_fail"], 100),
        "train790@flash_fail_rate_val395": (round(790 * p_fail), 395),
        "train790@optimistic_25%_val395": (round(790 * 0.25), 395),
        "train790@pessimistic_10%_val395": (round(790 * 0.10), 395),
    }
    return {k: budget_model(a, b) for k, (a, b) in scenarios.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    ev = fail_pool_evidence()
    rep = {"manifest": manifest_check(),
           "dedup": dedup_audit(),
           "fail_pool_evidence": ev,
           "budget_scenarios": scenario_table(ev),
           "decision": "保持 2:1:7 seed42 不重切分; 扩容 = 取消 train 80 截断 (Train790) + "
                       "val cache 从 100 覆盖到全 395 (需新的 S₀ val 评测, 下一轮 API);"
                       "训练失败池仍按各模型自己的有效 S₀ 失败动态生成"}
    with open(os.path.join(OUT, "expansion.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep["manifest"], ensure_ascii=False, indent=1)[:900])
    print(json.dumps(rep["dedup"]["prompt_sample_leak"], ensure_ascii=False))
    print(json.dumps(rep["dedup"]["near_dup_jaccard_0.8"], ensure_ascii=False)[:600])
    print(json.dumps(ev["train80"], ensure_ascii=False)[:400])
    print(json.dumps(ev["val100"], ensure_ascii=False), json.dumps(ev["test2765_s0"], ensure_ascii=False))
    print(json.dumps(rep["budget_scenarios"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
