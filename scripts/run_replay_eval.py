#!/usr/bin/env python3
"""Skill 评估/回放 (2026-12-15): 对任意 skill 文本在 LiveMath select 子集上评 pass + 完成率 + 截断率。

A. SkillOpt 候选: 调用 skillopt/scripts/eval_only.py (同 SkillOpt rollout 口径, 含其 shuffle) —
   python scripts/run_replay_eval.py skillopt-eval --skill X.md --split-dir <split> --out <dir> [--ids a,b]
B. 通用 71 题评测 (与 evolver probe 相同口径: 不打乱; 由本脚本 backend 直调):
   python scripts/run_replay_eval.py gate --skills a.md,b.md --out <dir> [--k 1] [--ids ...]
所有请求在 B 路径下走 backend (chat_target_message) 并记录 reasoning;
A 路径为 SkillOpt 内置 (无独立 reasoning 字段), 仅记录 pass。
"""
import argparse, json, os, sys, threading, time
ROOT = "/data/zhuldz/lunwen"
SKILLOPT = "/data/zhuldz/skillopt"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
SPLIT = os.path.join(SKILLOPT, "outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42")


def _items():
    sys.path.insert(0, os.path.join(SE, "runf_lib"))
    import tf_global_v2_math as m
    return m.load_split(SPLIT, "train", shuffle_seed=0)[:12] + m.load_split(SPLIT, "val", shuffle_seed=0), m


def skillopt_eval(a):
    import runpy
    prov = __import__("yaml").safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v3.2"]
    os.environ.update({
        "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
        "QWEN_CHAT_API_KEY": prov["api_key"], "QWEN_CHAT_BASE_URL": prov["base_url"].rstrip("/"),
        "QWEN_CHAT_MODEL": prov["model"], "TARGET_DEPLOYMENT": prov["model"],
        "QWEN_CHAT_AIGC_USER": prov.get("aigc_user", "zhuldz"),
        "TARGET_QWEN_CHAT_ENABLE_THINKING": "true", "TARGET_QWEN_CHAT_THINKING_FIELD": "auto",
        "TARGET_QWEN_CHAT_REASONING_EFFORT": "high", "TARGET_QWEN_CHAT_MAX_TOKENS": "32768",
        "TARGET_QWEN_CHAT_TEMPERATURE": "0.7", "QWEN_CHAT_STREAM_ON_LONG": "1",
        "QWEN_CHAT_TIMEOUT_SECONDS": "1800", "TF_RUN_ONE_TIMEOUT": "900",
    })
    sys.path.insert(0, SKILLOPT)
    os.makedirs(a.out, exist_ok=True)
    sys.argv = [os.path.join(SKILLOPT, "scripts/eval_only.py"),
                "--config", os.path.join(SKILLOPT, "configs/livemathematicianbench/default.yaml"),
                "--skill", a.skill, "--split", "valid_seen", "--out_root", a.out,
                "--cfg-options", f"env.split_dir={a.split_dir}", "env.max_completion_tokens=32768",
                "env.use_theorem=false", "env.use_sketch=false", "env.shuffle_choices=true",
                "env.workers=8", "--target_backend", "qwen_chat", "--optimizer_backend", "qwen_chat"]
    runpy.run_path(os.path.join(SKILLOPT, "scripts/eval_only.py"), run_name="__main__")


def gate(a):
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, SKILLOPT); sys.path.insert(0, "/data/zhuldz/lunwen/scripts")
    prov = __import__("yaml").safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v3.2"]
    os.environ.update({
        "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
        "QWEN_CHAT_API_KEY": prov["api_key"], "QWEN_CHAT_BASE_URL": prov["base_url"].rstrip("/"),
        "QWEN_CHAT_MODEL": prov["model"], "TARGET_DEPLOYMENT": prov["model"],
        "QWEN_CHAT_AIGC_USER": prov.get("aigc_user", "zhuldz"),
        "TARGET_QWEN_CHAT_ENABLE_THINKING": "true", "TARGET_QWEN_CHAT_THINKING_FIELD": "auto",
        "TARGET_QWEN_CHAT_REASONING_EFFORT": "high", "TARGET_QWEN_CHAT_MAX_TOKENS": "32768",
        "TARGET_QWEN_CHAT_TEMPERATURE": "0.7", "QWEN_CHAT_STREAM_ON_LONG": "1",
        "QWEN_CHAT_TIMEOUT_SECONDS": "1800", "TF_RUN_ONE_TIMEOUT": "900",
    })
    from skillopt.model import qwen_backend as qb
    import v3_thinking_common as vc
    os.makedirs(a.out, exist_ok=True)
    rec = vc.install_recorder(qb, log_path=os.path.join(a.out, "requests.jsonl"), commit_optimizer=None, tag="replay")
    items, m = _items()
    keep = set(a.ids.split(",")) if a.ids else None
    if keep:
        items = [it for it in items if str(it["id"]) in keep]
    skills = [open(p, encoding="utf-8").read().strip() for p in a.skills.split(",")]
    summary = {}
    for sk_path, sk in zip(a.skills.split(","), skills):
        def one(it):
            t = time.time(); res = {"qid": str(it["id"]), "gold": it["correct_choice"]["label"]}
            try:
                msg, usg = qb.chat_target_message(system=m._build_system(sk), user=m._build_user(it),
                                                  max_completion_tokens=32768, retries=3, stage=f"replay:{os.path.basename(sk_path)}", timeout=900)
                ch = (dict(getattr(msg, "metadata", {}) or {}).get("choice0") or {})
                ev = m.math_evaluate(msg.content or "", it["correct_choice"], it["choices"])
                res.update({"em": ev.get("em"), "pred": ev.get("predicted_label"), "finish": ch.get("finish_reason"),
                            "elapsed": round(time.time() - t, 1)})
            except Exception as e:  # noqa: BLE001
                res.update({"err": f"{type(e).__name__}: {str(e)[:200]}"})
            return res
        with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
            rows = list(ex.map(one, items))
        ok = [r for r in rows if "err" not in r]
        summary[sk_path] = {
            "n": len(rows), "n_ok": len(ok),
            "pass": sum(r.get("em") or 0 for r in ok) / max(1, len(ok)),
            "completed": sum(1 for r in ok if r.get("finish") == "stop") / max(1, len(ok)),
            "truncated": sum(1 for r in ok if r.get("finish") == "length"),
            "rows": rows,
        }
        print(json.dumps({k: v for k, v in summary[sk_path].items() if k != "rows"}, ensure_ascii=False), flush=True)
    json.dump(summary, open(os.path.join(a.out, "replay_summary.json"), "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("skillopt-eval")
    s.add_argument("--skill", required=True); s.add_argument("--split-dir", required=True); s.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--skills", required=True); g.add_argument("--out", required=True)
    g.add_argument("--ids", default=""); g.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "skillopt-eval":
        skillopt_eval(a)
    else:
        gate(a)


if __name__ == "__main__":
    main()
