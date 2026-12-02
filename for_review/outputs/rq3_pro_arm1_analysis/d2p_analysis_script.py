#!/usr/bin/env python3
"""#29 D2′ 离线分析 (Phase 1, 0 API): 在已有 Train80 / val100 / test 产物上回答 A–E。

A 合法性: 各池 infra 污染量, 清洗后的真实失败池。
B 覆盖度: Flash vs Pro vs GLM 训练失败池的题型/失败类型分布 (均来自 S₀ 单次采样, 不可比绝对大小)。
C 代表性: 单次失败是否稳定 —— 用 S₀ 同一模型的两份独立 cache (Pro pass2 / Flash 历史) 做重复观测。
D 多失败归纳: Pro train 57 道合法失败的 fail_reason 聚类, 统计"同一规则可覆盖多少题"。
E 成功对照: Pro train 19 道 S₀-pass 的题型/接口形态, 用作经验适用边界。

输入全部只读; 输出 outputs/rq3/d2p/offline_report.json + stdout 摘要。
禁止从 test 集 185 道回归提取任何训练经验 (D2′ 约束), 本脚本不读 test 结果文件。
"""
import json
import os
import re
from collections import Counter, defaultdict

ROOT = "/data/zhuldz/lunwen"
PRO = os.path.join(ROOT, "outputs/rq3/deepseek-v4-pro")
GLM = os.path.join(ROOT, "outputs/rq3/glm-5.2")
SEL = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline/"
                   "appsplus-skillopt-flash-20261111-v2/train/selection_eval_baseline/results.json")
SPLIT = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
OUT = os.path.join(ROOT, "outputs/rq3/d2p")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def as_items(obj):
    return list(obj.values()) if isinstance(obj, dict) else obj


def classify(it, meta=None):
    """题型分类 (APP5 全为 stdin/stdout 题, 故按 **IO 形态** 特征分类, 不跑代码)。

    test_code 格式: {"stdin": [...], "stdout": [...]}。分类只取决于题面的输入形态:
      multi_case  — 输入含用例数 T (首行/split 后为数字且测试含多组) 或题面出现 t test cases
      graph       — 题面出现 graph/tree/vertex/edge 等图论词
      string      — 题面出现 string/substring/palindrome 等
      math/count  — 其余
    """
    src = meta or it
    q = src.get("question", "") or ""
    tc = src.get("test_code")
    n_groups = len(tc.get("stdin", [])) if isinstance(tc, dict) else 0
    ql = q.lower()
    if re.search(r"\bt test ?cases?\b|\btest ?cases?\b|first line.{0,40}\b(t|q)\b", ql) or (
            n_groups and all(s.strip().split("\n")[0].strip().isdigit() for s in tc.get("stdin", [])[:3])):
        return "multi_case"
    for key, words in (("graph", ("graph", "vertex", "vertices", "edge", "tree", "path")),
                       ("string", ("string", "substring", "palindrome", "character", "letter")),
                       ("array", ("array", "sequence", "permutation", "subsequence"))):
        if sum(w in ql for w in words) >= 2:
            return key
    return "math_other"


def bucket(rs):
    out = {"total": len(rs), "pass": 0, "legal_fail": 0, "infra": 0}
    for r in rs:
        if r.get("agent_ok") is not True:
            out["infra"] += 1
        elif int(r.get("hard", 0)) == 1:
            out["pass"] += 1
        else:
            out["legal_fail"] += 1
    return out


def reason_kind(reason):
    s = str(reason or "")
    if "no parseable output" in s:
        return "no_parse"
    if s.startswith("stdout mismatch"):
        return "stdout_mismatch"
    if "IndentationError" in s or "SyntaxError" in s:
        return "syntax"
    if "NameError" in s:
        return "name_error"
    if "RuntimeError" in s:
        return "runtime_other"
    if "timeout" in s.lower() or "timed out" in s.lower():
        return "timeout"
    return "other"


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {}

    # ---------- A 合法性 ----------
    pro_tr = as_items(load_json(os.path.join(PRO, "train_s0_cache.json")))
    pro_va = as_items(load_json(os.path.join(PRO, "val_s0_cache.json")))
    glm_tr = as_items(load_json(os.path.join(GLM, "train_s0_cache.json")))
    glm_va = as_items(load_json(os.path.join(GLM, "val_s0_cache.json")))
    rep["A_legality"] = {"pro_train": bucket(pro_tr), "pro_val": bucket(pro_va),
                         "glm_train": bucket(glm_tr), "glm_val": bucket(glm_va)}

    # 题面元数据 (S₀ cache 里没有 question/test_code, 从 split 读)
    tr_meta = {str(it["id"]): it for it in as_items(load_json(os.path.join(SPLIT, "train/items.json")))}
    va_meta = {str(it["id"]): it for it in as_items(load_json(os.path.join(SPLIT, "val/items.json")))}

    # ---------- 题型分布 ----------
    for name, rs, meta in (("pro_train", pro_tr, tr_meta), ("glm_train", glm_tr, tr_meta),
                           ("pro_val", pro_va, va_meta), ("glm_val", glm_va, va_meta)):
        c = defaultdict(Counter)
        for r in rs:
            k = ("infra" if r.get("agent_ok") is not True
                 else "pass" if int(r.get("hard", 0)) == 1 else "legal_fail")
            c[classify(r, meta.get(str(r["id"])))][k] += 1
        rep.setdefault("A_by_type", {})[name] = {t: dict(v) for t, v in sorted(c.items())}

    # ---------- B 覆盖度 (Flash val100 vs Pro val100 vs GLM val100) ----------
    flash = as_items(load_json(SEL))
    swim = {str(r["id"]) for r in flash}
    def ng_ok(rs):
        return {str(r["id"]): r for r in rs if str(r["id"]) in swim and r.get("agent_ok") is True}
    f_by, p_by, g_by = ng_ok(flash), ng_ok(pro_va), ng_ok(glm_va)
    common = sorted(set(f_by) & set(p_by))

    def cell(ids, a, b):
        return Counter((int(a[i]["hard"]), int(b[i]["hard"])) for i in ids)
    rep["B_coverage_val"] = {
        "n_flash_valid": len(f_by), "n_pro_valid": len(p_by), "n_glm_valid": len(g_by),
        "flash_x_pro_2x2": {f"{k[0]}{k[1]}": v for k, v in sorted(cell(common, f_by, p_by).items())},
        "flash_fail_ids_n": sum(1 for r in f_by.values() if int(r["hard"]) == 0),
        "pro_fail_ids_n": sum(1 for r in p_by.values() if int(r["hard"]) == 0),
        "note": "Flash 用于选 100 题集, 故其 pass 率天然偏高 = 选择偏差, 不可直接比较绝对失败率",
    }

    # ---------- C 代表性: 同一模型两次独立 S₀ 观测的一致性 ----------
    rep["C_representativeness"] = {}
    p2 = os.path.join(PRO, "test_s0_cache.pos2.json")
    if os.path.exists(p2):
        a = {str(r["id"]): r for r in as_items(load_json(os.path.join(PRO, "test_s0_cache_snapshot_20261127T1415.json"))) if r.get("agent_ok")}
        b = {str(r["id"]): r for r in as_items(load_json(p2)) if r.get("agent_ok")}
        ids = sorted(set(a) & set(b))
        c = cell(ids, a, b)
        rep["C_representativeness"]["pro_S0_pass1_x_pass2"] = {
            "n_common": len(ids), "2x2": {f"{k[0]}{k[1]}": v for k, v in sorted(c.items())},
            "flip_rate_among_fail": round((c[(0, 1)] + c[(1, 0)]) / max(1, c[(0, 1)] + c[(0, 0)] + c[(1, 0)]), 4),
        }

    # ---------- D 多失败归纳 (Pro train legal fail) ----------
    pro_fail = [r for r in pro_tr if r.get("agent_ok") is True and int(r.get("hard", 0)) == 0]
    glm_fail = [r for r in glm_tr if r.get("agent_ok") is True and int(r.get("hard", 0)) == 0]
    kinds = Counter(reason_kind(r.get("fail_reason")) for r in pro_fail)
    types = Counter(classify(r, tr_meta.get(str(r["id"]))) for r in pro_fail)
    overlap_ids = {str(r["id"]) for r in pro_fail} & {str(r["id"]) for r in glm_fail}
    rep["D_multi_failure"] = {
        "n_legal_fail_pro": len(pro_fail),
        "by_reason_kind_pro": dict(kinds.most_common()),
        "by_type_pro": dict(types.most_common()),
        "type_x_reason_pro": {f"{t}|{k}": v for (t, k), v in sorted(Counter(
            (classify(r, tr_meta.get(str(r["id"]))), reason_kind(r.get("fail_reason")))
            for r in pro_fail).items())},
        "largest_shared_group_pro": max(kinds.values()) if kinds else 0,
        "share_covered_by_largest_group_pro": round(max(kinds.values()) / max(1, len(pro_fail)), 4),
        "n_legal_fail_glm": len(glm_fail),
        "glm_by_reason_kind": dict(Counter(reason_kind(r.get("fail_reason")) for r in glm_fail).most_common()),
        "cross_model_same_fail_id": sorted(overlap_ids, key=int),
        "cross_model_note": ("同一题在两个模型上都失败 ⟹ 该失败更可能与题目/接口相关而非模型采样; "
                             "仅在这些题上做 D2′-D 归纳, 可避免把采样噪声写成经验"),
        "fail_records": [{"id": r["id"], "model": m, "type": classify(r, tr_meta.get(str(r["id"]))),
                          "kind": reason_kind(r.get("fail_reason")),
                          "reason": str(r.get("fail_reason"))[:160]}
                         for m, rs in (("pro", pro_fail), ("glm", glm_fail)) for r in rs],
    }

    # ---------- E 成功对照 ----------
    pro_pass = [r for r in pro_tr if r.get("agent_ok") is True and int(r.get("hard", 0)) == 1]
    pt = {str(r["id"]): classify(r, tr_meta.get(str(r["id"]))) for r in pro_pass + pro_fail}
    rep["E_success_contrast"] = {
        "n_pass_pro": len(pro_pass),
        "by_type_pro": dict(Counter(pt[str(r["id"])] for r in pro_pass).most_common()),
        "fail_pass_type_overlap_pro": {
            t: {"n_pass": sum(1 for r in pro_pass if pt[str(r["id"])] == t),
                "n_fail": sum(1 for r in pro_fail if pt[str(r["id"])] == t)}
            for t in sorted(set(pt.values()))},
        "note": ("同一 IO 形态内既有 pass 又有 fail ⟹ 形态不是充分规则, 经验必须写成可判定的条件式; "
                 "成功题的 pass 记录本身可作为候选经验的**反例测试** (候选 skill 不得让这些题退化)"),
        "success_control_ids": sorted((str(r["id"]) for r in pro_pass), key=int),
    }

    with open(os.path.join(OUT, "offline_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: rep[k] for k in rep if not k.startswith("glm_")}, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    main()
