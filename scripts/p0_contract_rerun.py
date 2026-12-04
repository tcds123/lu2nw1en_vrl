#!/usr/bin/env python3
"""P0-2 契约审计重跑 (0 API): 用修好 stdin 的 _run_killed 重算 check_item。

背景: issue #28l — _run_killed 没给 stdin=PIPE, 所有 stdin 题参考解读不到输入,
      contract_*.json 里的 oracle_pass 全是对 stdin 题的低判。本脚本原样重算,
      不覆盖旧文件 (输出 contract_{split}_rerun.json)。
"""
import json, os, sys, time

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "code")); sys.path.insert(0, SE)
import appsplus_contract_oracle as O  # noqa: E402

OUT = os.path.join(ROOT, "outputs/rq3/p0_2_contract")


def main(split):
    d = json.load(open(f"/data/zhuldz/skillopt/data/appsplus_capped_seed42/{split}/items.json",
                       encoding="utf-8"))
    items = list(d.values()) if isinstance(d, dict) else d
    recs, t0 = [], time.time()
    for k, it in enumerate(items):
        recs.append(O.check_item(it))
        if k and k % 200 == 0:
            print(f"[{split}] {k}/{len(items)} elapsed {time.time()-t0:.0f}s "
                  f"oracle_full {sum(1 for r in recs if r.get('oracle_pass',0)>=r.get('n_pairs',1) and r.get('n_pairs'))}",
                  flush=True)
    p = os.path.join(OUT, f"contract_{split}_rerun.json")
    json.dump(recs, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    s = O.summarise(recs)
    print(json.dumps({"split": split, "path": p, **s}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
