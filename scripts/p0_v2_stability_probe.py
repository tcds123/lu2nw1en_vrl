#!/usr/bin/env python3
"""Issue #157 离线核实: evaluator v2 对同一 response 的非确定性 (0 API, 无生成)。

对 stage1 Val394 最终 run 的 394 份已存 response 用同一 evaluator_v2 重判 K 次,
在不同并行度下跑, 统计逐题通过次数的分布, 定位抖动题并给出机制线索 (fail_reason 种类变化)。

用法:
  python scripts/p0_v2_stability_probe.py --run-json <probe.json>   # 执行探针 (默认写 probe 文件)
  python scripts/p0_v2_stability_probe.py --analyze <probe.json>    # 只分析已存探针
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

ROOT = "/data/zhuldz/lunwen"
HERE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path = [p for p in sys.path if p]
sys.path.insert(0, os.path.join(HERE, "code"))
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, HERE)
os.chdir(ROOT)

VAL_ITEMS = "/data/zhuldz/skillopt/data/appsplus_capped_seed42/val/items.json"
FINAL_RUN = os.path.join(ROOT, "outputs/rq3/p0_stage1_val395_s0/run_20261202_124620/responses")
_K = 5  # 每题重判次数


def _work(fid):
    import appsplus_eval_v2 as V2
    items = {str(i["id"]): i for i in json.load(open(VAL_ITEMS))}
    it = items[fid]
    o = json.load(open(os.path.join(FINAL_RUN, fid + ".json")))
    out = []
    for _ in range(_K):
        r = V2.evaluate_v2(o["response"], it["test_code"], it["question"], starter_code="",
                           truncate=False)
        out.append({"hard": r["hard"], "pass_rate": r["pass_rate"],
                    "error_type": r.get("error_type", ""),
                    "fail_reason": (r.get("fail_reason") or "")[:160]})
    return fid, o["route"], o["hard"], out


def probe(workers, path):
    ids = sorted(f[:-5] for f in os.listdir(FINAL_RUN) if f.endswith(".json"))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_work, ids, chunksize=4))
    json.dump({"workers": workers, "k": _K, "rows": res}, open(path, "w"))
    return path


def _hard_from_reason(r):
    return r["hard"]


def analyze(path):
    d = json.load(open(path))
    rows = d["rows"]
    synth = Counter()          # 合成 (majority) 硬判据 → pass 数
    pass_n, full_n = 0, 0
    unstable = []
    for fid, route, stored, evs in rows:
        hs = [e["hard"] for e in evs]
        maj = 1 if sum(hs) * 2 > len(hs) else 0
        pass_n += maj
        prs = [e["pass_rate"] for e in evs if isinstance(e["pass_rate"], (int, float))]
        if prs and min(prs) >= 1.0:
            full_n += 1
        if len(set(hs)) > 1:
            rr = Counter(e["fail_reason"][:80] for e in evs)
            unstable.append({"id": fid, "route": route, "stored": stored, "hards": hs,
                             "pass_rates": [e["pass_rate"] for e in evs],
                             "reasons": dict(rr)})
    out = {"workers": d["workers"], "k": d["k"], "n": len(rows),
           "majority_pass": pass_n, "full_coverage_pass": full_n,
           "n_unstable": len(unstable), "unstable": unstable}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-json", nargs="?", const="/tmp/p0_v2_stability_probe_w{N}.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyze")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        p = (a.run_json or "").replace("{N}", str(a.workers)) or f"/tmp/p0_v2_stability_probe_w{a.workers}.json"
        print(probe(a.workers, p))
        analyze(p)
