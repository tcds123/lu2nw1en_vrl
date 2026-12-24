#!/usr/bin/env python3
"""Thinking ON/OFF 开关验收探针 — 共享网关 llm-openai-api + deepseek-v4-flash.

目的: 确认 thinking:{type:disabled} 在共享网关上真的关闭原生推理.
按手册要求: 完整请求 + reasoning_content + token usage + 结束原因, 不只看 reason_chars=0.
用 train 集题目 (不污染 test106). ON/OFF 同题对照.

Usage: python3 scripts/flash_study/thinking_switch_probe.py
输出: outputs/flash_thinking_study_20261216/thinking_probe/
"""
from __future__ import annotations
import json, os, sys, time, hashlib

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

# ── 路由: 与 Phase B 完全一致 (共享网关 llm-openai-api) ──
os.environ.setdefault("QWEN_CHAT_BASE_URL", "https://aimpapi.midea.com/t-aigc/llm-openai-api")
os.environ.setdefault("QWEN_CHAT_API_KEY", open(f"{ROOT}/configs/models_aimp.local.yaml").read() and
                      __import__("yaml").safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml"))["providers"]["deepseek-v4-flash"]["api_key"])
os.environ.setdefault("QWEN_CHAT_MODEL", "deepseek-v4-flash")
os.environ.setdefault("QWEN_CHAT_AIGC_USER", "zhuldz")
os.environ.setdefault("QWEN_CHAT_TEMPERATURE", "0.3")
os.environ.setdefault("TF_RUN_ONE_MAX_TOKENS", "16384")
os.environ.setdefault("TF_CAPTURE_REASONING", "1")
os.environ.setdefault("TF_RUN_ONE_TIMEOUT", "1800")

import flash_thinking_patch
from skillopt.model import qwen_backend
import tf_global_v2_math as m

OUT = f"{ROOT}/outputs/flash_thinking_study_20261216/thinking_probe"
os.makedirs(OUT, exist_ok=True)

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"


def run_probe(thinking_on: bool, items, skill, k=1):
    """用 patch install(thinking_on) 跑, 返回每题的完整记录."""
    # 每次重新 install — patch 是幂等的, 但 enable_thinking 参数不同时需重装
    # patch 用 _flash_patch_installed flag 防重装, 这里先清除
    qwen_backend._flash_patch_installed = False
    flash_thinking_patch.install(qwen_backend, enable_thinking=thinking_on)
    m.set_temp(m.EVAL_TEMP)

    results = []
    stage = f"probe_{'on' if thinking_on else 'off'}"
    for it in items:
        qid = str(it["id"])
        t0 = time.time()
        try:
            r = m.run_one(it, skill, stage, k=k, retries=2)
        except Exception as e:
            r = {"pass_rate": 0, "fail_reason": f"exception: {e}", "n_reason_chars": 0,
                 "n_completion_tokens": 0, "truncated": False, "predicted_label": "", "correct_label": ""}
        elapsed = time.time() - t0
        rec = {
            "qid": qid, "thinking": "on" if thinking_on else "off",
            "pass_rate": r.get("pass_rate"), "pred": r.get("predicted_label"),
            "gold": r.get("correct_label"), "truncated": r.get("truncated"),
            "n_reason_chars": r.get("n_reason_chars", 0),
            "n_completion_tokens": r.get("n_completion_tokens", 0),
            "n_reason_tokens": r.get("n_reason_tokens"),
            "fail_reason": r.get("fail_reason", ""),
            "elapsed_s": round(elapsed, 1),
        }
        results.append(rec)
        print(f"  [{stage}] {qid}: pass={r.get('pass_rate')} reason_chars={r.get('n_reason_chars',0)} "
              f"ct={r.get('n_completion_tokens',0)} trunc={r.get('truncated')} elapsed={elapsed:.1f}s", flush=True)
    return results


def main():
    # ── 选 3 道 train 题 (不污染 test106): 含 1 道已知难题 ──
    train = m.load_split(SPLIT, "train", shuffle_seed=0)
    # 选前 2 道 + 找 1 道 meta 题 (Phase B 已知 meta 题思考长)
    items = train[:2]
    val = m.load_split(SPLIT, "val", shuffle_seed=0)
    meta_items = [it for it in val if m.is_meta_item(it)]
    if meta_items:
        items.append(meta_items[0])  # 1 道 meta 题 (ON 时推理长, 验证 OFF 是否真能短)
    print(f"[probe] 选 {len(items)} 题: {[str(it['id']) for it in items]}")
    print(f"[probe] 路由: {os.environ.get('QWEN_CHAT_BASE_URL')}")
    print(f"[probe] 模型: {os.environ.get('QWEN_CHAT_MODEL')}")

    # ── 用 S0 skill (与 Phase B 同口径) ──
    skill = open("/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md").read()

    # ── 先 OFF 再 ON (OFF 快, ON 慢) ──
    print("\n=== Thinking OFF (thinking:{type:disabled}) ===")
    off_results = run_probe(False, items, skill)

    print("\n=== Thinking ON (thinking:{type:enabled}) ===")
    on_results = run_probe(True, items, skill)

    # ── 对照汇总 ──
    print("\n" + "=" * 80)
    print("★ Thinking ON/OFF 开关验收对照")
    print("=" * 80)
    print(f"{'qid':<14} {'mode':<5} {'pass':>5} {'reason_chars':>13} {'reason_tok':>11} {'ct':>6} {'trunc':>6} {'time':>7}")
    verdicts = []
    for o, n in zip(off_results, on_results):
        for rec in [o, n]:
            print(f"{rec['qid']:<14} {rec['thinking']:<5} {str(rec['pass_rate']):>5} {rec['n_reason_chars']:>13} "
                  f"{str(rec.get('n_reason_tokens')):>11} {rec['n_completion_tokens']:>6} {str(rec['truncated']):>6} {rec['elapsed_s']:>7}s")
        # 判定: OFF 时 reason_chars 应≈0, ON 时应>0
        off_reason = o["n_reason_chars"]
        on_reason = n["n_reason_chars"]
        off_clean = off_reason < 100  # OFF 应无原生推理 (阈值 100 字符容错)
        on_has = on_reason > 100
        switch_works = off_clean and on_has
        verdict = "✓ 开关有效" if switch_works else ("✗ 开关失效" if not off_clean else "? ON 无推理")
        verdicts.append({"qid": o["qid"], "off_reason_chars": off_reason, "on_reason_chars": on_reason,
                         "off_clean": off_clean, "on_has_reasoning": on_has, "switch_works": switch_works, "verdict": verdict})
        print(f"  → {verdict} (OFF reason={off_reason}, ON reason={on_reason})")

    # ── 保存 ──
    report = {
        "route": os.environ.get("QWEN_CHAT_BASE_URL"),
        "model": os.environ.get("QWEN_CHAT_MODEL"),
        "n_items": len(items),
        "off_results": off_results, "on_results": on_results, "verdicts": verdicts,
        "switch_verified": all(v["switch_works"] for v in verdicts),
    }
    out_fp = f"{OUT}/probe_report.json"
    with open(out_fp, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[probe] 报告 → {out_fp}")
    print(f"[probe] ★ 开关验收: {'✓ 全部有效, 可启动 OFF 实验' if report['switch_verified'] else '✗ 存在失效, 不可启动 OFF 实验'}")


if __name__ == "__main__":
    main()
