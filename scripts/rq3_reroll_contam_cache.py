#!/usr/bin/env python3
"""#194 污染缓存重采: 对 cache 中源日志 completion_tokens>THRESH 的行删掉, 使 runner 重采。

背景: 旧 SkillOpt Test 进程用 --stream 0, 但在某时段 completion_tokens 暴增 (5.5e5/题, 疑
服务端注入长思维流), 这些行完成后写入 cache。截断到第 605 行时把 560 个污染行一起冻结进
`arm_skillopt_test_cache.json`。按"源日志行 completion_tokens"识别污染 (同批无污染行均 <1e5;
新进程实测 ~5e3), 删除这些 qid 后 runner 的 todo 会自然重采, 其余有效行保留。

非破坏: 原 cache 备份为 *.pre194.bak; 只删不补, 不加权、不改 id 集。
"""
import json, shutil, sys
from datetime import datetime

ROOT = "/data/zhuldz/lunwen"
CACHE = ROOT + "/outputs/rq3/deepseek-v4-pro/arm_skillopt_test_cache.json"
CALLS = ROOT + "/outputs/rq3/deepseek-v4-pro/calls_arm_skillopt.jsonl"
CUT = "2026-12-08T10:15:00+00:00"   # 旧污染运行结束 / 截断时刻
THRESH = 50000                       # 每 attempt 合理 completion < ~2e4; >5e4 视为服务端注入

def t(s): return datetime.fromisoformat(s).timestamp()

def main(apply=False):
    rows = [json.loads(l) for l in open(CALLS)]
    src = {}
    for r in rows:
        if t(r["ts"]) < t(CUT):
            src[r["item_id"]] = r          # 取该 qid 在污染时段内最后一行
    cache = json.load(open(CACHE))
    bad = sorted(k for k in cache if src.get(k) and (src[k].get("completion_tokens") or 0) > THRESH)
    keep = {k: v for k, v in cache.items() if k not in bad}
    print(f"cache={len(cache)} 污染={len(bad)} 保留={len(keep)}")
    if not apply:
        print("dry-run；加 --apply 写入")
        return
    shutil.copy(CACHE, CACHE + ".pre194.bak")
    json.dump(keep, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"removed": bad, "kept": sorted(keep), "thresh": THRESH, "cut": CUT},
              open(ROOT + "/outputs/rq3/deepseek-v4-pro/_logs/contam_194_removed.json", "w"),
              ensure_ascii=False, indent=2)
    print(f"已备份 {CACHE}.pre194.bak；删除 {len(bad)} 行，待重采 {len(keep)}→ 目标 2765")

if __name__ == "__main__":
    main("--apply" in sys.argv)
