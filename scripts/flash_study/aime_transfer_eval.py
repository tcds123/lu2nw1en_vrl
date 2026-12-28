#!/usr/bin/env python3 -I
"""AIME25/26 冻结技能迁移终评 — 双模型 (Flash / GLM) 统一口径.

执行书 §五 T2/T3: 零训练迁移, k=3, 30 题/年/臂, 数值契约 <answer>\\boxed{N}</answer>.
技能正文逐字保留 (LiveMathBench 冻结技能), 仅适配 AIME 外围提示 + 数值评分器.

复用:
  - eval_aime24_multiseed: _build_system / _build_user / extract_int_answer / evaluate_aime
    (项目已有正式 AIME 数值契约, SCORER_VERSION=aime_int_strict_20261020 已冻结)
  - qwen_backend.chat_target_message: 捕获 reasoning_content / finish_reason / usage
  - flash_thinking_patch (Flash 路由, thinking on) / glm_backend_patch (GLM 路由, content 回填)

路由:
  --route flash: 装闪流式补丁, thinking on (32K Thinking ON, 与 LiveMathBench 源实验一致)
  --route glm:   装 GLM 解析补丁, thinking off (QWEN_CHAT_ENABLE_THINKING=false)

输出:
  --out: 问题级 jsonl (id, pass_rate, n_pass, n_samples, truncated, infra_fail, pred, gold, tokens)
  --samples-out: 逐样本 jsonl (id, sample_idx, em, finish_reason, pred, gold, completion_tokens, reasoning_chars, parse_status)
  --out.summary.json: 聚合 (mean_pass, any_pass, trunc, infra, tokens, dist)

断点续跑: --append 跳过已完成题.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

os.environ.setdefault("QWEN_CHAT_MAX_TOKENS", "65536")
os.environ.setdefault("TARGET_QWEN_CHAT_MAX_TOKENS", "65536")

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/scripts/flash_study")
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution")
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

import tf_global_v2_math as m  # EVAL_TEMP, set_temp, _eval_workers
from skillopt.model import qwen_backend
from eval_aime24_multiseed import _build_system, _build_user, extract_int_answer, evaluate_aime, SCORER_VERSION


def run_one_aime(item, skill_content, stage, k, max_tokens, timeout, capture_cb=None):
    """AIME 单题 k 次采样, 用 chat_target_message 捕获 reasoning/finish/usage.

    与 tf_global_v2_aime.run_one 区别:
      - 用 chat_target_message (捕获 reasoning + finish_reason + tokens, 满足执行书截断/token 台账要求)
      - max_tokens 由参数传入 (非硬编码 4096), 支持 32K
      - 逐样本 capture_cb 持久化 (含 parse_status / reasoning_chars / completion_tokens)
    """
    qid = str(item["id"])
    system = _build_system(skill_content)
    user = _build_user(item)
    gold = str(item["answer"])
    n_pass = 0
    k_err = 0
    last_pred = None
    last_resp = ""
    last_finish = None
    last_reasoning = ""
    s_idx = 0
    for _ in range(max(1, k)):
        try:
            _msg, _usg = qwen_backend.chat_target_message(
                system=system, user=user,
                max_completion_tokens=max_tokens, retries=2,
                stage=stage, timeout=timeout)
            response = _msg.content or ""
            _meta = dict(getattr(_msg, "metadata", {}) or {})
            _ch0 = _meta.get("choice0") or {}
            _rm = _ch0.get("message") or {}
            reasoning = (_rm.get("reasoning_content") or _rm.get("reasoning") or "")
            finish_reason = _meta.get("finish_reason")
            ev = evaluate_aime(response, gold)
            if ev["em"]:
                n_pass += 1
            last_pred = ev.get("predicted_answer")
            last_resp = response
            last_finish = finish_reason
            last_reasoning = reasoning
            if capture_cb is not None:
                try:
                    capture_cb({
                        "id": qid, "sample_idx": s_idx,
                        "raw_response_len": len(response),
                        "extracted_answer": last_pred, "gold": int(gold) if gold.lstrip("-").isdigit() else gold,
                        "em": ev["em"], "parse_status": "parsed" if last_pred is not None else "no_int",
                        "finish_reason": finish_reason, "truncated": (finish_reason == "length"),
                        "reasoning_chars": len(str(reasoning)),
                        "completion_tokens": int((_usg or {}).get("completion_tokens") or 0),
                        "prompt_tokens": int((_usg or {}).get("prompt_tokens") or 0),
                        "fail_reason": "",
                    })
                except Exception:
                    pass
        except Exception as e:
            k_err += 1
            if capture_cb is not None:
                try:
                    capture_cb({
                        "id": qid, "sample_idx": s_idx, "raw_response_len": 0,
                        "extracted_answer": None, "gold": int(gold) if gold.lstrip("-").isdigit() else gold,
                        "em": 0.0, "parse_status": "exception",
                        "finish_reason": None, "truncated": False, "reasoning_chars": 0,
                        "completion_tokens": 0, "prompt_tokens": 0,
                        "fail_reason": f"exception: {e!r}",
                    })
                except Exception:
                    pass
        s_idx += 1
    res = {
        "id": qid, "pass_rate": n_pass / max(1, k), "n_pass": n_pass,
        "n_samples": max(1, k), "n_error": k_err,
        "pred": last_pred if last_pred is not None else "",
        "gold": gold, "response": last_resp,
        "finish_reason": last_finish, "truncated": (last_finish == "length"),
        "reasoning_chars": len(str(last_reasoning)),
    }
    return res


def load_aime_file(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            it["id"] = str(it["id"])  # 统一 id 为字符串
            items.append(it)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="臂名: S0 / SkillOpt / EvolverE")
    ap.add_argument("--skill", required=True, help="skill 文件路径")
    ap.add_argument("--data", required=True, help="AIME jsonl 数据路径 (aime25.jsonl / aime26.jsonl)")
    ap.add_argument("--year", required=True, help="年份标签: 25 / 26")
    ap.add_argument("--budget", type=int, default=32768, help="推理预算 max_tokens (Flash 32K)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", required=True, help="问题级 jsonl 输出")
    ap.add_argument("--samples-out", default=None)
    ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--route", required=True, choices=["flash", "glm"], help="模型路由")
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--items", default=None, help="补测白名单: 逗号分隔 id")
    a = ap.parse_args()

    trace_dir = a.trace_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"trace_{a.arm}_y{a.year}")
    samples_out = a.samples_out or (a.out + ".samples.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(trace_dir, exist_ok=True)

    os.environ["TF_CAPTURE_REASONING"] = "1"
    os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(a.budget)
    os.environ["TF_RUN_ONE_TIMEOUT"] = "1800"
    qwen_backend.set_trace_dir(trace_dir)

    # 路由适配
    if a.route == "glm":
        os.environ.setdefault("QWEN_CHAT_ENABLE_THINKING", "false")
        import glm_backend_patch
        glm_backend_patch.install_glm_parse_patch(qwen_backend)
        print(f"[aime-eval] GLM 路由: thinking=off, glm_parse_patch", flush=True)
    else:
        import flash_thinking_patch
        flash_thinking_patch.install(qwen_backend, enable_thinking=(a.thinking == "on"))
        print(f"[aime-eval] Flash 路由: thinking={'on' if a.thinking=='on' else 'off'}, flash_thinking_patch", flush=True)

    qwen_backend.TARGET_CONFIG.max_tokens = a.budget
    qwen_backend.TARGET_CONFIG.use_max_completion_tokens = True
    skill = open(a.skill, encoding="utf-8").read().strip()
    m.set_temp(m.EVAL_TEMP)
    print(f"[aime-eval] EVAL_TEMP={m.EVAL_TEMP} SCORER_VERSION={SCORER_VERSION}", flush=True)

    items = load_aime_file(a.data)
    print(f"[aime-eval] arm={a.arm} year={a.year} budget={a.budget} k={a.k} route={a.route} "
          f"n={len(items)} skill={len(skill)}c workers={a.workers}", flush=True)

    if a.items:
        wl = {x.strip() for x in a.items.split(",") if x.strip()}
        items = [it for it in items if str(it["id"]) in wl]
        print(f"[aime-eval] 白名单: {len(wl)} ids → 匹配 {len(items)} 题", flush=True)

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
            print(f"[aime-eval] append: 跳过已完成 {len(done_ids)} 题", flush=True)
            items = [it for it in items if str(it["id"]) not in done_ids]

    def make_cb(qid, gold):
        def cb(cap):
            rec = {
                "id": qid, "sample_idx": cap.get("sample_idx"),
                "finish_reason": cap.get("finish_reason"), "truncated": cap.get("truncated"),
                "em": cap.get("em"), "pred": cap.get("extracted_answer"), "gold": cap.get("gold"),
                "parse_status": cap.get("parse_status"),
                "reasoning_chars": cap.get("reasoning_chars", 0),
                "completion_tokens": cap.get("completion_tokens"),
                "prompt_tokens": cap.get("prompt_tokens"),
                "fail_reason": cap.get("fail_reason", ""),
            }
            try:
                samp_fp.write(json.dumps(rec, ensure_ascii=False) + "\n"); samp_fp.flush()
            except Exception:
                pass
        return cb

    t0 = time.time()
    rows = []
    n_done = 0
    n_total = len(items)
    stage = f"aime_y{a.year}_{a.arm}"
    with ThreadPoolExecutor(max_workers=m._eval_workers(a.workers)) as ex:
        futs = {}
        for it in items:
            futs[ex.submit(run_one_aime, it, skill, stage, a.k, a.budget, 1800,
                           make_cb(str(it["id"]), str(it["answer"])))] = it
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": str(it["id"]), "pass_rate": 0.0, "n_pass": 0, "n_samples": a.k,
                     "n_error": a.k, "pred": "", "gold": str(it["answer"]),
                     "finish_reason": None, "truncated": False, "reasoning_chars": 0,
                     "fail_reason": f"exception: {e}"}
            infra_fail = (r.get("n_error", 0) >= max(1, r.get("n_samples", 0)) and r.get("n_pass", 0) == 0)
            row = {"id": str(r["id"]), "year": a.year, "arm": a.arm,
                   "pass_rate": r["pass_rate"], "n_pass": r["n_pass"], "n_samples": r["n_samples"],
                   "n_error": r.get("n_error", 0), "infra_fail": infra_fail,
                   "truncated": r.get("truncated"), "finish_reason": r.get("finish_reason"),
                   "pred": r.get("pred"), "gold": r.get("gold"),
                   "reasoning_chars": r.get("reasoning_chars", 0),
                   "fail_reason": r.get("fail_reason", "")}
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n"); out_fp.flush()
            rows.append(row)
            n_done += 1
            if n_done % 5 == 0 or n_done <= 5:
                print(f"[aime-eval] y{a.year}/{a.arm} {n_done}/{n_total} id={row['id']} "
                      f"pass={row['pass_rate']:.2f} trunc={row['truncated']} "
                      f"pred={row['pred']} gold={row['gold']} {int(time.time()-t0)}s", flush=True)
    out_fp.close(); samp_fp.close()

    pr = [r["pass_rate"] for r in rows]
    mean = sum(pr) / len(pr) if pr else 0.0
    trunc = sum(1 for r in rows if r["truncated"])
    n_infra = sum(1 for r in rows if r.get("infra_fail"))
    parse_fail = sum(1 for r in rows if r["pred"] in ("", None) and not r.get("infra_fail"))
    print(f"\n[aime-eval] DONE y{a.year} arm={a.arm} route={a.route} n={len(rows)} "
          f"mean_pass={mean:.4f} n_pass_total={sum(r['n_pass'] for r in rows)} "
          f"trunc={trunc} infra={n_infra} parse_fail={parse_fail} "
          f"wall={int(time.time()-t0)}s", flush=True)
    json.dump({"arm": a.arm, "year": a.year, "route": a.route, "budget": a.budget,
               "k": a.k, "thinking": a.thinking, "scorer_version": SCORER_VERSION,
               "n": len(rows), "mean_pass": mean,
               "n_pass_total": sum(r["n_pass"] for r in rows),
               "n_samples_total": sum(r["n_samples"] for r in rows),
               "truncated": trunc, "n_infra_fail": n_infra, "parse_fail": parse_fail,
               "dist": dict(Counter(round(p, 2) for p in pr)),
               "wall_s": int(time.time() - t0),
               "skill_path": a.skill, "data": a.data, "trace_dir": trace_dir},
              open(a.out + ".summary.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
