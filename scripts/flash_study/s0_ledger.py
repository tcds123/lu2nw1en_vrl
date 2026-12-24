#!/usr/bin/env python3
"""Flash Thinking study — S₀ runner with per-sample token ledger (Stage 0/2/4).

在 select71 (train18+val53) 上跑 S₀ skill, k 次采样, 同时产出:
  1. <out>.jsonl           — 问题级聚合 (与 xflash_s0_plateau 同口径, 可复用 cache)
  2. <out>.samples.jsonl   — 逐样本逐调用台账: sample_idx/finish/truncated/tokens/reasoning/em/wall
  3. <trace_dir>/*.jsonl   — qwen_backend 逐调用 trace (TRACE_DIR 启用, 含完整 messages/response/usage)

复用既有机制:
  - flash_thinking_patch.install(qwen_backend)  → thinking:{type:enabled} + 流式 (docs/flash_thinking_verified_20261214.md)
  - run_one(capture_cb=...)                      → runf_lib/tf_global_v2_math.py 已有的逐样本捕获钩子
  - qwen_backend.get_last_call_meta()            → 当前线程最近一次调用的 finish_reason/completion_tokens/...
  - qwen_backend.set_trace_dir() / TRACE_DIR     → 逐调用 trace (qwen_backend.py:174-215)

trace 经 _chat_messages_impl 在 _post_chat_completion 返回后落盘 → patch 不破坏 trace (已核实)。

用法 (由 launch 脚本注入 route/key/AIGC-USER):
  python scripts/flash_study/s0_ledger.py --k 5 --max-tokens 32768 \
      --out outputs/flash_thinking_study_20261216/s0/s0.jsonl \
      --trace-dir outputs/flash_thinking_study_20261216/s0/trace \
      --cache outputs/flash_thinking_study_20261216/s0/s0_cache_k5.json
  # 冒烟: --items 202601:45  (单题, 1 API 验证台账落盘)
"""
from __future__ import annotations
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
    ap.add_argument("--out", required=True, help="问题级 jsonl 输出路径")
    ap.add_argument("--cache", default=None, help="S₀ cache json 输出路径 (evolver 复用)")
    ap.add_argument("--trace-dir", default=None, help="逐调用 trace 目录 (默认 <out>/../trace)")
    ap.add_argument("--samples-out", default=None, help="逐样本台账 (默认 <out>.samples.jsonl)")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--items", default=None, help="逗号分隔 id 白名单 (冒烟用), 默认 select71 全量")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--append", action="store_true", help="追加模式 (复用旧 run_one 断点续跑)")
    a = ap.parse_args()

    trace_dir = a.trace_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), "trace")
    samples_out = a.samples_out or (a.out + ".samples.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(trace_dir, exist_ok=True)

    # 必须在首次真实调用前 install patch + 启用 trace + capture
    os.environ["TF_CAPTURE_REASONING"] = "1"
    os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["TF_RUN_ONE_TIMEOUT"] = os.environ.get("TF_RUN_ONE_TIMEOUT", "1800")
    qwen_backend.set_trace_dir(trace_dir)
    flash_thinking_patch.install(qwen_backend, enable_thinking=bool(a.thinking))

    s0 = open(S0, encoding="utf-8").read().strip()
    items = m.load_split(SPLIT, "train", shuffle_seed=0) + m.load_split(SPLIT, "val", shuffle_seed=0)
    if a.items:
        want = {x.strip() for x in a.items.split(",") if x.strip()}
        items = [it for it in items if str(it["id"]) in want]
    print(f"[s0-ledger] select n={len(items)} k={a.k} max_tokens={a.max_tokens} thinking={a.thinking} "
          f"trace={trace_dir} workers={a.workers}", flush=True)

    mode = "a" if a.append else "w"
    samp_fp = open(samples_out, mode, encoding="utf-8")
    out_fp = open(a.out, mode, encoding="utf-8")
    done_ids = set()
    if a.append and a.out:
        try:
            for line in open(a.out, encoding="utf-8"):
                d = json.loads(line)
                done_ids.add(d["id"])
        except FileNotFoundError:
            pass
        if done_ids:
            print(f"[s0-ledger] append: 跳过已完成 {len(done_ids)} 题", flush=True)
            items = [it for it in items if str(it["id"]) not in done_ids]

    def make_cb(qid, gold):
        def cb(cap):
            # 逐样本台账: 补 qid/gold + 当前线程最近调用的 token 元信息
            rec = {
                "id": qid, "sample_idx": cap.get("sample_idx"),
                "finish_reason": cap.get("finish_reason"),
                "truncated": cap.get("truncated"),
                "em": cap.get("em"),
                "pred": cap.get("extracted_answer", ""),
                "gold": gold,
                "parse_status": cap.get("parse_status"),
                "reasoning_chars": cap.get("reasoning_chars", 0),
                "fail_reason": cap.get("fail_reason", ""),
            }
            meta = qwen_backend.get_last_call_meta() or {}
            rec["completion_tokens"] = meta.get("completion_tokens")
            rec["prompt_tokens"] = meta.get("prompt_tokens")
            rec["max_tokens_used"] = meta.get("max_tokens")
            rec["call_stage"] = meta.get("stage")
            try:
                samp_fp.write(json.dumps(rec, ensure_ascii=False) + "\n"); samp_fp.flush()
            except Exception:
                pass
        return cb

    t0 = time.time()
    rows = []
    n_done = 0
    with ThreadPoolExecutor(max_workers=m._eval_workers(a.workers)) as ex:
        futs = {}
        for it in items:
            gold = (it.get("correct_choice") or {}).get("label", "")
            futs[ex.submit(m.run_one, it, s0, "xflash_s0_ledger", a.k, 3, make_cb(str(it["id"]), gold))] = it
        for fut in as_completed(futs):
            it = futs[fut]
            r = fut.result()
            row = {"id": str(it["id"]), "pass_rate": max(0.0, r["pass_rate"]),
                   "n_pass": r.get("n_pass"), "n_samples": r.get("n_samples"),
                   "truncated": r.get("truncated"), "fail_reason": r.get("fail_reason", ""),
                   "n_reason_chars": r.get("n_reason_chars"), "n_completion_tokens": r.get("n_completion_tokens"),
                   "n_reason_tokens": r.get("n_reason_tokens"),
                   "pred": r.get("predicted_label"), "gold": r.get("correct_label")}
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n"); out_fp.flush()
            rows.append(row)
            n_done += 1
            print(f"[s0-ledger] {n_done}/{len(items)} {row['id']} pass={row['pass_rate']:.2f} "
                  f"trunc={row['truncated']} rc={row['n_reason_chars']} ct={row['n_completion_tokens']} "
                  f"{int(time.time()-t0)}s", flush=True)
    out_fp.close(); samp_fp.close()

    if a.cache:
        m.set_temp(m.EVAL_TEMP)
        cache = {r["id"]: {"pass_rate": r["pass_rate"]} for r in rows}
        cache["_manifest"] = m.build_cache_manifest(s0, a.k, m.EVAL_TEMP, 0,
                                                    m.load_split(SPLIT, "train", shuffle_seed=0)
                                                    + m.load_split(SPLIT, "val", shuffle_seed=0),
                                                    SPLIT, "train+val")
        json.dump(cache, open(a.cache, "w"), ensure_ascii=False)
        # 稳定符号链接: s0/s0_cache_k{K}.json → 本次实际 cache (evolver/skillopt 用稳定路径复用)
        canon = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.out))),
                             f"s0_cache_k{a.k}.json")
        try:
            if os.path.islink(canon) or os.path.exists(canon):
                os.remove(canon)
            os.symlink(os.path.abspath(a.cache), canon)
            print(f"[s0-ledger] canonical cache symlink → {canon}", flush=True)
        except OSError:
            pass

    pr = [r["pass_rate"] for r in rows]
    mean = sum(pr) / len(pr) if pr else 0.0
    trunc = sum(1 for r in rows if r["truncated"])
    print(f"\n[s0-ledger] DONE n={len(rows)} mean_pass_rate(k={a.k})={mean:.4f} "
          f"items_any_pass={sum(1 for p in pr if p>0)} trunc_tasks={trunc}/{len(rows)} "
          f"({trunc/len(rows):.2%}) wall={int(time.time()-t0)}s", flush=True)
    json.dump({"n": len(rows), "k": a.k, "max_tokens": a.max_tokens, "mean_pass_rate": mean,
               "items_any_pass": sum(1 for p in pr if p > 0),
               "truncated_tasks": trunc, "trace_dir": trace_dir,
               "dist": dict(Counter(round(p, 2) for p in pr)),
               "wall_s": int(time.time() - t0)},
              open(a.out + ".summary.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
