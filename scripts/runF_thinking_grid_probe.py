#!/usr/bin/env python3
"""Run F — Thinking 推理强度对照 (原始 HTTP, 真实 LiveMath select 题).

A-F 组: OFF / int5 / int10 / int20 / low(50) / high(75).
参数经 chat_template_kwargs={thinking:true, reasoning_effort:N} (文档格式)。
stream=true 记录首 token 延迟 / 总时 / reasoning chunks; 区分连接/读取/整体超时。
记录 reasoning tokens / 最终答案 / 正确性 / finish_reason / 参数回显。
"""
import argparse, json, sys, time, urllib.request, yaml, os, threading

ROOT = "/data/zhuldz/lunwen"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
URL = "https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions"

GROUPS = [
    ("A_off",   {"thinking": False}),
    ("B_int5",  {"thinking": True, "reasoning_effort": 5}),
    ("C_int10", {"thinking": True, "reasoning_effort": 10}),
    ("D_int20", {"thinking": True, "reasoning_effort": 20}),
    ("E_low50", {"thinking": True, "reasoning_effort": "low"}),
    ("F_high",  {"thinking": True, "reasoning_effort": "high"}),
]


def stream_call(messages, ctk, max_tokens, connect_to, read_to):
    """返回 dict: 首token延迟, 总时, reasoning_chars, content, finish, usage, 参数回显, 错误分类."""
    body = {"model": "volcengine-deepseek-v4.1-flash", "messages": messages,
            "max_tokens": max_tokens, "temperature": 1.0, "top_p": 1.0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": ctk}
    t0 = time.time()
    first_tok = None
    reasoning_parts, content_parts = [], []
    usage, finish = None, None
    try:
        req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {KEY}"}, method="POST")
        with urllib.request.urlopen(req, timeout=connect_to) as r:
            for raw in r:
                if time.time() - t0 > read_to:
                    return {"error": "read_timeout", "elapsed": round(time.time()-t0, 1),
                            "first_tok": first_tok, "reasoning_chars": sum(len(x) for x in reasoning_parts)}
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices", []):
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    d = ch.get("delta") or {}
                    rc = d.get("reasoning_content")
                    cc = d.get("content")
                    if (rc or cc) and first_tok is None:
                        first_tok = round(time.time() - t0, 2)
                    if rc:
                        reasoning_parts.append(rc)
                    if cc:
                        content_parts.append(cc)
        return {"error": None, "elapsed": round(time.time()-t0, 1), "first_tok": first_tok,
                "reasoning_chars": sum(len(x) for x in reasoning_parts),
                "reasoning_head": "".join(reasoning_parts)[:200],
                "content": "".join(content_parts), "finish": finish, "usage": usage}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:150]}", "elapsed": round(time.time()-t0, 1),
                "first_tok": first_tok, "reasoning_chars": sum(len(x) for x in reasoning_parts)}


def main():
    global KEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="202602:41,202512:25,202602:16")
    ap.add_argument("--max_tokens", type=int, default=65536)
    ap.add_argument("--connect_to", type=float, default=60)
    ap.add_argument("--read_to", type=float, default=900)
    ap.add_argument("--groups", default="A,B,C,D,E,F")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "rl/train/verl1/skill_evolution/runf_lib"))
    sys.path.insert(0, "/data/zhuldz/skillopt")
    import tf_global_v2_math as m
    KEY = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml")))["providers"]["glm-5.2"]["api_key"]
    s0 = open(S0, encoding="utf-8").read()
    items = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    want = [x.strip() for x in a.ids.split(",") if x.strip()]
    sel = [a.split(",")[0] for a in a.groups.split(",")]
    groups = [g for g in GROUPS if any(g[0].startswith(gid) for gid in sel)]
    with open(a.out, "a", encoding="utf-8") as fo:
        for qid in want:
            it = items[qid]
            msgs = [{"role": "system", "content": m._build_system(s0)},
                    {"role": "user", "content": m._build_user(it)}]
            for gname, ctk in groups:
                r = stream_call(msgs, ctk, a.max_tokens, a.connect_to, a.read_to)
                ev = m.math_evaluate(r.get("content") or "", it["correct_choice"], it["choices"]) if not r.get("error") else {}
                rec = {"qid": qid, "group": gname, "ctk": ctk, "max_tokens": a.max_tokens,
                       "elapsed": r.get("elapsed"), "first_tok": r.get("first_tok"),
                       "reasoning_chars": r.get("reasoning_chars"), "finish": r.get("finish"),
                       "usage_ct": (r.get("usage") or {}).get("completion_tokens"),
                       "pred": ev.get("predicted_label"), "correct": ev.get("correct_label"), "em": ev.get("em"),
                       "error": r.get("error"), "reasoning_head": r.get("reasoning_head")}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                print(f"{qid} {gname:8s} t={r.get('elapsed')}s first={r.get('first_tok')}s "
                      f"reason={r.get('reasoning_chars')} ct={rec['usage_ct']} finish={r.get('finish')} "
                      f"em={rec['em']} err={r.get('error')}", flush=True)


if __name__ == "__main__":
    main()
