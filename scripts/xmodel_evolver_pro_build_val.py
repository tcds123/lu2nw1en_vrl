#!/usr/bin/env python3
"""Pro (deepseek-v4-pro) Val S₀ 响应 → Evolver --s0_cache_val (list-of-dicts, 0 API).

Evolver 在 L1123 以 `{str(r["id"]): r for r in json.load(open(args.s0_cache_val))}` 读 —
需要 list 形态 (每项含 id/hard/pass_rate...), 非 dict-by-id。

源: Pro Val S₀ 全量 394 响应 (run_val_20261203_092301/responses/*.json),
    schema 同 Evolver run_one 输出 (id/hard/soft/pass_rate/agent_ok/...).
出: pro_val_s0_cache.json (list, 394 条) — Evolver --s0_cache_val.

范围: 仅 val394; 不含 train/test。
"""
import json
import os

VAL_RESP_DIR = ("/data/zhuldz/lunwen/outputs/rq3/p0_xmodel_deepseek_v4_pro/"
                "run_val_20261203_092301/responses")
OUT = "/data/zhuldz/lunwen/outputs/rq3/xmodel_evolver_pro_20261203/pro_val_s0_cache.json"


def main():
    rows = []
    for fn in os.listdir(VAL_RESP_DIR):
        if not fn.endswith(".json"):
            continue
        r = json.load(open(os.path.join(VAL_RESP_DIR, fn), encoding="utf-8"))
        rows.append(r)
    rows.sort(key=lambda r: str(r["id"]))
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    n_ok = sum(1 for r in rows if r.get("agent_ok") is not False)
    n_hard = sum(int(r.get("hard", 0)) for r in rows)
    print(f"[out] val cache (list): {OUT}")
    print(f"[stat] n={len(rows)} | agent_ok(True)={n_ok} | infra(False)={len(rows)-n_ok} | hard(sum)={n_hard}")
    if len(rows) != 394:
        print(f"[WARN] val 响应 {len(rows)} != 394")
    return {"n": len(rows), "ok": n_ok, "hard": n_hard, "out": OUT}


if __name__ == "__main__":
    main()
