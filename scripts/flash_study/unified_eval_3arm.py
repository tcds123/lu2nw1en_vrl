#!/usr/bin/env python3
"""Flash Thinking study — 三臂统一评估 (Phase B, 2026-12-18 周末计划).

在 test106 (valid_unseen) 上, 对 S₀ / SkillOpt / Evolver 三臂 skill,
分别用 16K / 32K / 64K 预算, k=3 采样, 产出逐样本台账 + 问题级聚合 + trace.

特性:
  - 断点续跑: 每配置每题完成后写 jsonl, resume 跳过已完成 (--append)
  - 统一口径: 同 EVAL_TEMP, 同 Thinking, 同判分, 同 test106
  - 不据 test106 结果反向修改 Skill
  - 逐样本 token 台账 (completion/prompt/reasoning)
  - 逐调用 trace (TRACE_DIR)

用法 (由 launch 脚本注入 env):
  python scripts/flash_study/unified_eval_3arm.py \
      --arm S0 --skill /path/to/initial.md \
      --budget 32768 --k 3 \
      --out outputs/flash_thinking_study_20261216/unified_eval/S0_32K.jsonl \
      --trace-dir outputs/.../unified_eval/trace_S0_32K \
      --workers 15
  # 断点续跑: 加 --append
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

# ── max_tokens 必须在 import qwen_backend 前设 (单例 import 时锁定) ──
# 这里设一个安全默认值, 实际由 --budget 覆盖 (通过 env + 单例双重设置)
os.environ.setdefault("QWEN_CHAT_MAX_TOKENS", "65536")
os.environ.setdefault("TARGET_QWEN_CHAT_MAX_TOKENS", "65536")

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

import tf_global_v2_math as m
from skillopt.model import qwen_backend
import flash_thinking_patch

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="臂名: S0 / SkillOpt / Evolver")
    ap.add_argument("--skill", required=True, help="skill 文件路径")
    ap.add_argument("--budget", type=int, required=True, help="推理预算 (max_tokens): 16384/32768/65536")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", required=True, help="问题级 jsonl 输出")
    ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--samples-out", default=None)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--append", action="store_true", help="断点续跑: 跳过已完成题")
    ap.add_argument("--split", default="test", help="数据分割: test (106题, 默认) / train+val (select71)")
    ap.add_argument("--items", default=None, help="补测白名单: 逗号分隔的题 id (仅重跑这些题, 用于 infra_fail 补测)")
    ap.add_argument("--thinking", default="on", choices=["on", "off"], help="原生 Thinking 开关: on (默认) / off")
    ap.add_argument("--route", default="flash", choices=["flash", "glm"], help="模型路由: flash(共享网关 thinking.type) / glm(aimp-glm enable_thinking)")
    a = ap.parse_args()

    trace_dir = a.trace_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"trace_{a.arm}_{a.budget}")
    samples_out = a.samples_out or (a.out + ".samples.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(trace_dir, exist_ok=True)

    # ── 关键: 设置 max_tokens (env + 单例双重) ──
    os.environ["TF_CAPTURE_REASONING"] = "1"
    os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(a.budget)
    os.environ["TF_RUN_ONE_TIMEOUT"] = "1800"
    qwen_backend.set_trace_dir(trace_dir)
    # ★ 路由适配: Flash/Pro 共享网关用 thinking.type (flash_thinking_patch);
    #   GLM 用 enable_thinking (chat_template_kwargs), 不装 flash patch (字段不兼容).
    if a.route == "glm":
        # GLM: enable_thinking=False 由 QWEN_CHAT_ENABLE_THINKING env 控制 (qwen_backend 读此)
        os.environ.setdefault("QWEN_CHAT_ENABLE_THINKING", "false")
        print(f"[eval] GLM 路由: 不装 flash_thinking_patch, enable_thinking=false (env)", flush=True)
    else:
        flash_thinking_patch.install(qwen_backend, enable_thinking=(a.thinking == "on"))
    # 双重保险: 直接设单例
    qwen_backend.TARGET_CONFIG.max_tokens = a.budget
    qwen_backend.TARGET_CONFIG.use_max_completion_tokens = True

    skill = open(a.skill, encoding="utf-8").read().strip()

    # ── 显式设评测温度 (与 eval_on/eval_paired 同口径 EVAL_TEMP=0.3) ──
    # run_one docstring 说"温度由调用方 set_temp 设定", 不调会落到 env 默认 (巧合相等不可靠).
    m.set_temp(m.EVAL_TEMP)
    print(f"[unified-eval] EVAL_TEMP={m.EVAL_TEMP} (显式设置)", flush=True)

    # ── 加载 items ──
    if a.split == "test":
        items = m.load_split(SPLIT, "test", shuffle_seed=0)
    elif a.split in ("train+val", "select71"):
        items = m.load_split(SPLIT, "train", shuffle_seed=0) + m.load_split(SPLIT, "val", shuffle_seed=0)
    else:
        items = m.load_split(SPLIT, a.split, shuffle_seed=0)

    print(f"[unified-eval] arm={a.arm} budget={a.budget} k={a.k} split={a.split} n={len(items)} "
          f"skill={len(skill)}c workers={a.workers}", flush=True)

    # ── 补测白名单: 仅保留指定 id 的题 (用于 infra_fail 补测) ──
    if a.items:
        whitelist = {x.strip() for x in a.items.split(",") if x.strip()}
        items = [it for it in items if str(it["id"]) in whitelist]
        print(f"[unified-eval] items 白名单: {len(whitelist)} ids → 匹配 {len(items)} 题", flush=True)
    print(f"[unified-eval] TARGET_CONFIG.max_tokens={qwen_backend.TARGET_CONFIG.max_tokens} "
          f"use_max_completion_tokens={qwen_backend.TARGET_CONFIG.use_max_completion_tokens}", flush=True)

    # ── 断点续跑 ──
    mode = "a" if a.append else "w"
    out_fp = open(a.out, mode, encoding="utf-8")
    samp_fp = open(samples_out, mode, encoding="utf-8")
    done_ids = set()
    if a.append:
        try:
            for line in open(a.out, encoding="utf-8"):
                d = json.loads(line)
                done_ids.add(d["id"])
        except FileNotFoundError:
            pass
        if done_ids:
            print(f"[unified-eval] append: 跳过已完成 {len(done_ids)} 题", flush=True)
            items = [it for it in items if str(it["id"]) not in done_ids]

    def make_cb(qid, gold):
        def cb(cap):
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
            try:
                samp_fp.write(json.dumps(rec, ensure_ascii=False) + "\n"); samp_fp.flush()
            except Exception:
                pass
        return cb

    t0 = time.time()
    rows = []
    n_done = 0
    n_total = len(items)
    stage = f"unified_{a.arm}_{a.budget}"
    with ThreadPoolExecutor(max_workers=m._eval_workers(a.workers)) as ex:
        futs = {}
        for it in items:
            gold = (it.get("correct_choice") or {}).get("label", "")
            futs[ex.submit(m.run_one, it, skill, stage, a.k, 3, make_cb(str(it["id"]), gold))] = it
        for fut in as_completed(futs):
            it = futs[fut]
            infra_fail = False
            try:
                r = fut.result()
            except Exception as e:
                r = {"pass_rate": 0.0, "n_pass": 0, "n_samples": 0, "truncated": False,
                     "fail_reason": f"exception: {e}", "n_reason_chars": 0,
                     "n_completion_tokens": 0, "n_reason_tokens": 0,
                     "predicted_label": "", "correct_label": "", "n_error": 0}
                infra_fail = True
            # 基础设施弃题识别: run_one 抛异常, 或 k 次采样全部异常 (n_error == n_samples).
            # 这些不是数学答错, 汇总时须排除而非计入 delta, 否则单向拉低污染配对比较.
            if r.get("n_error", 0) >= max(1, r.get("n_samples", 0)) and r.get("n_pass", 0) == 0:
                infra_fail = True
            row = {"id": str(it["id"]), "pass_rate": max(0.0, r["pass_rate"]),
                   "n_pass": r.get("n_pass"), "n_samples": r.get("n_samples"),
                   "truncated": r.get("truncated"), "fail_reason": r.get("fail_reason", ""),
                   "n_reason_chars": r.get("n_reason_chars"), "n_completion_tokens": r.get("n_completion_tokens"),
                   "n_reason_tokens": r.get("n_reason_tokens"),
                   "n_error": r.get("n_error", 0), "infra_fail": infra_fail,
                   "pred": r.get("predicted_label"), "gold": r.get("correct_label")}
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n"); out_fp.flush()
            rows.append(row)
            n_done += 1
            if n_done % 10 == 0 or n_done <= 5:
                print(f"[unified-eval] {a.arm}/{a.budget} {n_done}/{n_total} {row['id']} "
                      f"pass={row['pass_rate']:.2f} trunc={row['truncated']} "
                      f"ct={row['n_completion_tokens']} {int(time.time()-t0)}s", flush=True)
    out_fp.close(); samp_fp.close()

    pr = [r["pass_rate"] for r in rows]
    mean = sum(pr) / len(pr) if pr else 0.0
    trunc = sum(1 for r in rows if r["truncated"])
    n_infra = sum(1 for r in rows if r.get("infra_fail"))
    ct = [r.get("n_completion_tokens", 0) or 0 for r in rows]
    total_ct = sum(ct)
    mean_ct = total_ct / len(ct) if ct else 0
    print(f"\n[unified-eval] DONE arm={a.arm} budget={a.budget} n={len(rows)} "
          f"mean_pass={mean:.4f} any_pass={sum(1 for p in pr if p>0)} "
          f"trunc={trunc}/{len(rows)}({trunc/len(rows):.2%}) "
          f"infra_fail={n_infra} total_ct={total_ct} mean_ct={mean_ct:.0f} wall={int(time.time()-t0)}s", flush=True)
    json.dump({"arm": a.arm, "budget": a.budget, "k": a.k, "split": a.split,
               "n": len(rows), "mean_pass": mean,
               "any_pass": sum(1 for p in pr if p > 0),
               "truncated_tasks": trunc, "trunc_rate": trunc / len(rows) if rows else 0,
               "n_infra_fail": n_infra,
               "total_completion_tokens": total_ct, "mean_completion_tokens": mean_ct,
               "dist": dict(Counter(round(p, 2) for p in pr)),
               "wall_s": int(time.time() - t0),
               "skill_path": a.skill, "trace_dir": trace_dir},
              open(a.out + ".summary.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
