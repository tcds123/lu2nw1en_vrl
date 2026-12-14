#!/usr/bin/env python3
"""Flash V4.1 Thinking — 小规模真实 select 题预算探测 (2026-12-10).

走与正式进化一致的 run_one 链路 (tf_global_v2_math.run_one → math_evaluate),
强制流式 + thinking(true, reasoning_effort=5)。对每道真实题在若干输出预算 (16K/32K)
下各跑 eval_k 次, 记录: 完成率 (finish=stop vs length), 正确率, 推理字符, 耗时, 截断。
目的: 定单次输出预算 (不强制 Thinking 赢 Non-thinking; 只要能完整作答即可)。

用法:
  python3 scripts/runF_flash_thinking_probe.py --ids 202602:41,202512:25 --budgets 16384,32768 --k 1 --out X.jsonl
"""
import argparse, json, os, sys, time, yaml
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/zhuldz/lunwen"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="202602:41,202512:25,202602:10")
    ap.add_argument("--budgets", default="16384,32768")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-reasoning", action="store_true", help="把完整 reasoning 全文落 .reasoning (供离线分析)")
    a = ap.parse_args()

    sys.path.insert(0, "/data/zhuldz/lunwen/scripts")
    sys.path.insert(0, os.path.join(ROOT, "rl/train/verl1/skill_evolution/runf_lib"))
    sys.path.insert(0, "/data/zhuldz/skillopt")

    key = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml")))["providers"]["glm-5.2"]["api_key"]
    _maxts = max(int(x) for x in a.budgets.split(","))
    os.environ.update({
        "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
        "QWEN_CHAT_API_KEY": key,
        "QWEN_CHAT_BASE_URL": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1",
        "QWEN_CHAT_MODEL": "volcengine-deepseek-v4.1-flash",
        "QWEN_CHAT_AIGC_USER": "zhuldz",
        "QWEN_CHAT_TEMPERATURE": "0.0",
        "QWEN_CHAT_ENABLE_THINKING": "true",
        # 关键: config.max_tokens 默认 8000 会压掉 token_limit=min(budget, 8000)。
        # 必须设到 ≥ 最大预算, 否则所有 budget 实际只发 8000 (首轮 16K/32K 同结果根因)。
        "QWEN_CHAT_MAX_TOKENS": str(_maxts),
        "QWEN_CHAT_TIMEOUT_SECONDS": str(int(a.timeout)),
        "TF_CAPTURE_REASONING": "1",
        "TF_RUN_ONE_TIMEOUT": str(int(a.timeout)),
        "TF_REASONING_EFFORT": "5",
    })

    from skillopt.model import qwen_backend
    import qwen_stream_patch
    import runF_flash_thinking_patch
    # 正确顺序: 先装 stream patch (内层, 据 payload.stream 分流), 再装最外层改写补丁 (同时强制
    # stream:True + thinking payload), 让 stream patch 看到 stream:True 走流式分支。
    # 出站: message → 最外层(fix) → stream patch(分流) → base post。
    qwen_stream_patch.install(qwen_backend, enabled=True)

    def install_flash_fix(qb, effort=5):
        base = qb._post_chat_completion  # = stream patch 的 _post

        def _fix(payload, timeout, config):
            p = dict(payload)
            p["stream"] = True
            p["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": effort}
            return base(p, timeout, config)
        qb._post_chat_completion = _fix

    install_flash_fix(qwen_backend, effort=5)

    import tf_global_v2_math as m
    s0 = open(S0, encoding="utf-8").read()
    val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    train = {str(i["id"]): i for i in m.load_split(SPLIT, "train", shuffle_seed=0)}
    items = {**train, **val}
    want = [x.strip() for x in a.ids.split(",") if x.strip()]
    budgets = [int(x) for x in a.budgets.split(",")]

    def one(qid, budget, k):
        it = items[qid]
        os.environ["TF_RUN_ONE_MAX_TOKENS"] = str(budget)
        caps = []
        t0 = time.time()
        res = m.run_one(it, s0, stage="probe", k=1, retries=2, capture_cb=caps.append)
        el = round(time.time() - t0, 1)
        c = caps[-1] if caps else {}
        if a.dump_reasoning and c.get("reasoning"):
            _d = a.out + ".reasoning"
            with open(_d, "a", encoding="utf-8") as df:
                df.write(json.dumps({"qid": qid, "budget": budget, "k": k,
                                     "finish_reason": c.get("finish_reason"),
                                     "reasoning": c.get("reasoning")}, ensure_ascii=False) + "\n")
        return {"qid": qid, "budget": budget, "k": k, "elapsed": el,
                "em": c.get("em"), "pass_rate": res.get("pass_rate"),
                "agent_ok": res.get("agent_ok"), "n_error": res.get("n_error"),
                "truncated": c.get("truncated"), "finish_reason": c.get("finish_reason"),
                "reasoning_chars": c.get("reasoning_chars"),
                "predicted_label": c.get("extracted_answer"),
                "raw_head": (c.get("raw_response") or "")[:160],
                "fail_reason": c.get("fail_reason") or res.get("fail_reason")}

    tasks = [(q, b, k) for q in want for b in budgets for k in range(a.k)]
    print(f"probe: {len(tasks)} calls, ids={want}, budgets={budgets}, k={a.k}", flush=True)
    with open(a.out, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, *t): t for t in tasks}
        for f in futs:
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"args": futs[f], "error": f"{type(e).__name__}: {e}"}
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            print(f"{r.get('qid')} B={r.get('budget')} t={r.get('elapsed')}s em={r.get('em')} "
                  f"trunc={r.get('truncated')} finish={r.get('finish_reason')} "
                  f"reason={r.get('reasoning_chars')} err={r.get('error')} | {r.get('args')}", flush=True)


if __name__ == "__main__":
    main()
