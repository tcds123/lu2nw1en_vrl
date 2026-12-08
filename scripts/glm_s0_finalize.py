#!/usr/bin/env python3
"""GLM S₀ 缓存 finalize (0 API) — 把 rq3_a_s0_train / rq3_b_eval_val 的产物整成
evolver 可直接消费的 `--s0_cache_train` / `--s0_cache_val` 形态。

规则 (与 Pro 产物对齐, 用户 2026-12-04 指令):
- train(785): 输出 **dict id->row**, 仅保留 agent_ok=True 的合法题 (infra agent_ok=False 剔除,
  不进失败池也不进训练题; 见 #43 结论)。Pro 同口径为 777 合法题。
- val(394):   输出 **list**, 保留全部 394 (valid 390 + 4 infra 哨兵); agent_ok 原样保留,
  net_gate 在所有 agent_ok=True 题上做全配对比较。

失败池本身**不在此生成** — evolver 的 build_pool 从 train cache 内 hard==0 题取。

用法:
  python scripts/glm_s0_finalize.py \
     --train-src outputs/rq3/glm-5.2-s0-v2/train_s0_cache.json \
     --val-src   outputs/rq3/glm-5.2-s0-v2/val_s0_cache.json \
     --out-dir   outputs/rq3/glm-5.2-s0-v2
"""
import argparse
import json
import os


def _as_rows(obj):
    if isinstance(obj, dict):
        return list(obj.values())
    return list(obj)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-src", required=True)
    ap.add_argument("--val-src", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    train_rows = _as_rows(json.load(open(a.train_src, encoding="utf-8")))
    val_rows = _as_rows(json.load(open(a.val_src, encoding="utf-8")))

    train_ok = {str(r["id"]): r for r in train_rows if r.get("agent_ok") is True}
    train_drop = sorted(str(r["id"]) for r in train_rows if r.get("agent_ok") is not True)
    val_list = sorted(val_rows, key=lambda r: int(r["id"]))

    os.makedirs(a.out_dir, exist_ok=True)
    tp = os.path.join(a.out_dir, "glm_train_s0_cache.json")
    vp = os.path.join(a.out_dir, "glm_val_s0_cache.json")
    json.dump(train_ok, open(tp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(val_list, open(vp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    def _fails(rows):
        return sum(1 for r in rows if int(r.get("hard", 0)) == 0 and r.get("agent_ok") is True)

    train_fail = _fails(train_ok.values())
    val_ok = [r for r in val_list if r.get("agent_ok") is True]
    val_fail = _fails(val_ok)
    summary = {
        "train_src": a.train_src, "val_src": a.val_src,
        "train_in": len(train_rows), "train_ok": len(train_ok),
        "train_dropped_infra": train_drop,
        "train_fail_pool": train_fail,
        "val_in": len(val_rows), "val_out": len(val_list),
        "val_ok": len(val_ok), "val_infra": len(val_list) - len(val_ok),
        "val_fail_pool": val_fail,
        "train_out": tp, "val_out": vp,
    }
    json.dump(summary, open(os.path.join(a.out_dir, "glm_s0_finalize_summary.json"),
                            "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
