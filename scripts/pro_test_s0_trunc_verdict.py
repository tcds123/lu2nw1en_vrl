#!/usr/bin/env python3
"""Pro Test S₀ 截断嫌疑复核 (只读判分, 不改 cache、不改协议、0 写回 Test cache)。

背景: pro_test_s0_cache.json 有 71/2765 行 pass_rate=-3.0, 全是 error_type=None 的
EmptyCode (finish=length 截断 → 抽取失败)。原 `_evaluate_d5` 把这些当成 hard=0 永久记入
Test S₀, 使基线 Test hard_rate 系统性偏低 (0.7277 含 71 个截断空题)。

本脚本**只**对 pro_test_s0_cache.json 中 pass_rate==-3.0 的题重新判分:
  用已落盘的 `extracted_code` / `code` 字段 (deliverable, 不再调模型) 喂 `_evaluate_d5`,
  得到"该模型已产出代码"下的判定 → 把"截断抽不出"与"代码真错"区分开。
不触网、不改 cache 文件、不放宽任何门。产出 evidence 供冻结后正式判分口径裁定。

用法: python scripts/pro_test_s0_trunc_verdict.py
"""
import importlib.util
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
EVOLVER = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
CACHE = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203/pro_test_s0_cache.json"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"


def _load_evolver():
    spec = importlib.util.spec_from_file_location("tf_evolver", EVOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ev = _load_evolver()
    test_items = {str(it["id"]): it for it in ev.load_split(SPLIT_DIR, "test", truncate=True)}
    cache = json.load(open(CACHE, encoding="utf-8"))
    vals = cache if isinstance(cache, list) else list(cache.values())
    neg = [r for r in vals if r.get("pass_rate") == -3.0]
    print(f"[verify] test rows={len(vals)} pass=-3={len(neg)}")

    recovered, still_fail, no_code = 0, 0, 0
    rows = []
    for r in neg:
        qid = str(r["id"])
        code = (r.get("extracted_code") or "").strip()
        if not code:
            code = (r.get("code") or "").strip()
        it = test_items.get(qid)
        if not code or it is None:
            no_code += 1
            rows.append({"id": qid, "verdict": "no_code_or_missing_item"})
            continue
        try:
            verdict = ev._evaluate_d5(code, it.get("test_code", ""), it.get("question", ""))
        except Exception as e:  # noqa: BLE001
            rows.append({"id": qid, "verdict": "eval_error", "err": repr(e)[:200]})
            no_code += 1
            continue
        hard = int(verdict.get("hard", 0))
        if hard == 1:
            recovered += 1
        else:
            still_fail += 1
        rows.append({"id": qid, "verdict": "recovered_pass" if hard else "still_fail",
                     "re_eval_pass_rate": verdict.get("pass_rate"),
                     "re_eval_fail_reason": str(verdict.get("fail_reason", ""))[:160]})

    summary = {
        "note": "ctx-len-exceeded/截断题复核; 只读判分, 不改 cache/协议",
        "n_pass_minus3": len(neg),
        "recovered_pass_when_code_present": recovered,
        "still_fail_when_code_present": still_fail,
        "no_code_or_unresolved": no_code,
        "split_dir": SPLIT_DIR,
        "cache": CACHE,
        "rows": rows,
    }
    out = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203/pro_test_s0_trunc_verdict.json"
    json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, ensure_ascii=False, indent=1))
    print(f"[verify] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
