#!/usr/bin/env python3
"""Three-arm Flash+Thinking 的 S₀ 臂: 在 select71 (train18+val53) 上跑 S₀, k 次采样, 并落盘 S₀ cache。

既产出 S₀ 臂结果, 又产出 evolver/SkillOpt 复用的 s0_cache (build_cache_manifest 身份与 evolver 一致的调用方式)。

用法: python scripts/xflash_s0_plateau.py --k 5 --max-tokens 32768 \
        --out outputs/xmodel/xflash_s0_20261214_arm.jsonl --cache outputs/xmodel/xflash_s0_cache_k5.json
环境: 由 launch 脚本注入 route/key/AIGC-USER。
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

import tf_global_v2_math as m
from skillopt.model import qwen_backend
import flash_thinking_patch

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--thinking", type=int, default=1)
    a = ap.parse_args()

    os.environ["TF_CAPTURE_REASONING"] = "1"
    os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["TF_RUN_ONE_TIMEOUT"] = os.environ.get("TF_RUN_ONE_TIMEOUT", "1800")
    flash_thinking_patch.install(qwen_backend, enable_thinking=bool(a.thinking))

    s0 = open(S0, encoding="utf-8").read().strip()
    items = m.load_split(SPLIT, "train", shuffle_seed=0) + m.load_split(SPLIT, "val", shuffle_seed=0)
    print(f"[s0] select n={len(items)} k={a.k} max_tokens={a.max_tokens} thinking={a.thinking}", flush=True)

    out = open(a.out, "a", encoding="utf-8")
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=m._eval_workers(20)) as ex:
        futs = {ex.submit(m.run_one, it, s0, "xflash_s0", a.k, 3): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            r = fut.result()
            # run_one 已用 m.set_temp 外部温度; 这里评测温度由 launch 注入 QWEN_CHAT_TEMPERATURE
            row = {"id": str(it["id"]), "pass_rate": max(0.0, r["pass_rate"]),
                   "n_pass": r.get("n_pass"), "n_samples": r.get("n_samples"),
                   "truncated": r.get("truncated"), "fail_reason": r.get("fail_reason", ""),
                   "n_reason_chars": r.get("n_reason_chars"), "n_completion_tokens": r.get("n_completion_tokens"),
                   "pred": r.get("predicted_label"), "gold": r.get("correct_label")}
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
            rows.append(row)
            print(f"[s0] {len(rows)}/{len(items)} {row['id']} pass={row['pass_rate']:.2f} "
                  f"trunc={row['truncated']} rc={row['n_reason_chars']} {int(time.time()-t0)}s", flush=True)
    out.close()

    # manifest 以本实验实际 k 记录 → evolver 用同一 k + split + temp + shuffle_seed 即可逐条命中
    # (load_s0_cache_with_manifest 严格校验; 不符则 evolver 现场重算, 安全)。
    m.set_temp(m.EVAL_TEMP)
    cache = {r["id"]: {"pass_rate": r["pass_rate"]} for r in rows}
    cache["_manifest"] = m.build_cache_manifest(s0, a.k, m.EVAL_TEMP, 0, items, SPLIT, "train+val")
    json.dump(cache, open(a.cache, "w"), ensure_ascii=False)

    pr = [r["pass_rate"] for r in rows]
    mean = sum(pr) / len(pr)
    trunc_rate = sum(1 for r in rows if r["truncated"]) / len(rows)
    stop_n = sum(1 for r in rows if r.get("pass_rate", -1) >= 0 and not r["truncated"])
    print(f"\n[s0] DONE n={len(rows)} mean_pass_rate(k={a.k})={mean:.4f} "
          f"items_any_pass={sum(1 for p in pr if p>0)} trunc_tasks={sum(1 for r in rows if r['truncated'])}/{len(rows)}"
          f" ({trunc_rate:.2%}) wall={int(time.time()-t0)}s", flush=True)
    print(f"[s0] pass_rate dist: {dict(sorted(Counter(round(p,2) for p in pr).items()))}", flush=True)
    json.dump({"n": len(rows), "k": a.k, "mean_pass_rate": mean,
               "items_any_pass": sum(1 for p in pr if p > 0),
               "truncated_tasks": sum(1 for r in rows if r["truncated"]),
               "dist": dict(Counter(round(p, 2) for p in pr)),
               "wall_s": int(time.time() - t0)},
              open(a.out + ".summary.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
