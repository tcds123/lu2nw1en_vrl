#!/usr/bin/env python3
"""Run F — Pro (deepseek-v4-pro) Thinking 接口最小验证 (LiveMath, ≥2026-12-10).

只发少量真实请求 (~6 calls), 验证:
  A. Pro 路由下 thinking 开关 (chat_template_kwargs.enable_thinking / reasoning_effort) 的真实效果:
     reasoning_content 是否出现; 与 non-think 的 completion_tokens 差异。
  B. finish_reason 是否 length (截断) / stop; usage 统计 (prompt/completion/reasoning tokens)。
  C. 128K 上下文: 发 max_tokens 64K 请求, 看是否被服务端接受或静默钳制。
Key 只从 configs 读, 不打印。输出 JSONL 到 --out。
用法: python scripts/runF_pro_thinking_probe.py --n 2 --out outputs/xmodel/pro_thinking_probe.jsonl
"""
import argparse, json, os, sys, time, urllib.request
import yaml

ROOT = "/data/zhuldz/lunwen"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
TMPL = os.path.join(ROOT, "rl/train/verl1/skill_evolution/runf_lib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="题目数 (每 mode)")
    ap.add_argument("--max_tokens", type=int, default=65536, help="请求输出上限 (测 128K 上下文/64K 输出)")
    ap.add_argument("--modes", default="no_think,think_serverdef,think_explicit",
                    help="逗号分隔: no_think / think_serverdef / think_explicit")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, TMPL); sys.path.insert(0, "/data/zhuldz/skillopt")
    import tf_global_v2_math as m
    prov = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml")))["providers"]["deepseek-v4-pro"]
    key, url = prov["api_key"], prov["base_url"].rstrip("/") + "/chat/completions"
    s0 = open(S0, encoding="utf-8").read()
    items = m.load_split(SPLIT, "val", shuffle_seed=0)[: args.n]

    def payload(item, mode):
        body = {"model": "deepseek-v4-pro",
                "messages": [{"role": "system", "content": m._build_system(s0)},
                             {"role": "user", "content": m._build_user(item)}],
                "max_tokens": args.max_tokens, "stream": False, "temperature": 0.0}
        if mode == "no_think":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif mode == "think_explicit":
            body["chat_template_kwargs"] = {"enable_thinking": True}
        # think_serverdef: 不注入 (server default)
        return body

    with open(args.out, "a", encoding="utf-8") as fo:
        for item in items:
            for mode in [x.strip() for x in args.modes.split(",") if x.strip()]:
                body = payload(item, mode)
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json",
                                                      "Authorization": f"Bearer {key}"}, method="POST")
                t = time.time()
                rec = {"item": str(item["id"]), "mode": mode, "req_max_tokens": args.max_tokens,
                       "thinking_field": body.get("chat_template_kwargs")}
                try:
                    with urllib.request.urlopen(req, timeout=900) as r:
                        j = json.loads(r.read())
                    ch = j["choices"][0]; msg = ch.get("message") or {}
                    rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    rec.update({"status": "OK", "latency_s": round(time.time() - t, 1),
                                "finish_reason": ch.get("finish_reason"),
                                "content_chars": len(msg.get("content") or ""),
                                "reasoning_chars": len(str(rc)),
                                "reasoning_head": str(rc)[:300],
                                "usage": j.get("usage")})
                    # 评分链路验证: math_evaluate 能否从未截断的 content 抽标签
                    ev = m.math_evaluate(msg.get("content") or "", item["correct_choice"], item["choices"])
                    rec["parsed_label"] = ev.get("predicted_label", "")
                    rec["correct_label"] = ev.get("correct_label", "")
                    rec["em"] = ev["em"]
                except Exception as e:  # noqa: BLE001
                    rec.update({"status": "FAIL", "latency_s": round(time.time() - t, 1),
                                "err": repr(e)[:400]})
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                print(json.dumps({k: rec.get(k) for k in
                                  ["item", "mode", "status", "finish_reason", "reasoning_chars",
                                   "content_chars", "em", "usage"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
