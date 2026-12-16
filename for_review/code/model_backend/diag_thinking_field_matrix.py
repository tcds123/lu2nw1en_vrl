#!/usr/bin/env python3
"""Thinking 字段 × 模型 矩阵诊断 (2026-12-14).

目的: 同一真实 LiveMath 题 + 同一 S₀ system prompt, 只改 thinking 字段写法与预算,
确定每个模型"真正开启 reasoning"的字段, 并观察在真实科研题上能否 finish=stop 出答案。

不复用任何 backend, 直接发 HTTP, 确保 payload 与响应逐字节可查, 字段全部落盘。

用法:
  python scripts/diag_thinking_field_matrix.py <provider> <out.jsonl> <id1,id2,...> \
      [--variants A,B,C,D] [--maxt 16384] [--answers 1,2]
provider ∈ {glm-5.2, deepseek-v3.2, deepseek-v4-pro, deepseek-v4-flash}
"""
import argparse, json, os, sys, time, threading, urllib.request, urllib.error
import yaml

ROOT = "/data/zhuldz/lunwen"
PROV = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"

sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
import tf_global_v2_math as m  # noqa: E402  (只借 load_split/_build_system/_build_user/math_evaluate, 不发网络)

# 字段变体: 名称 -> payload 增量
VARIANTS = {
    "A": {},                                                     # 无字段 (基线)
    "B": {"chat_template_kwargs": {"enable_thinking": True}},    # 旧 backend 写法
    "C": {"thinking": {"type": "enabled"}},                      # OpenAI 风格 thinking
    "D": {"reasoning_effort": "high"},                           # reasoning_effort
    "E": {"thinking": {"type": "enabled"}, "stream": True},      # thinking + 强制流式
    "F": {"reasoning_effort": "medium"},
}


def url_of(prov):
    b = prov["base_url"].rstrip("/")
    if b.endswith("/v1"):
        return b + "/chat/completions"
    return b + "/v1/chat/completions"


def parse_nonstream(raw):
    j = json.loads(raw)
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    rc = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("reasoning_text") or ""
    return {"finish": ch.get("finish_reason"), "content": msg.get("content") or "",
            "reasoning": rc, "usage": j.get("usage") or {}, "raw_keys": sorted(msg.keys())}


def parse_sse(raw):
    """聚合 SSE: 记录 delta.content / delta.reasoning_content 以及可选 usage."""
    cp, rp, fr, usage = [], [], None, {}
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            j = json.loads(data)
        except json.JSONDecodeError:
            continue
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices") or []:
            fr = ch.get("finish_reason") or fr
            d = ch.get("delta") or ch.get("message") or {}
            if d.get("content"):
                cp.append(d["content"])
            if d.get("reasoning_content"):
                rp.append(d["reasoning_content"])
    return {"finish": fr, "content": "".join(cp), "reasoning": "".join(rp), "usage": usage}


def call(prov, body, timeout):
    req = urllib.request.Request(
        url_of(prov), data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + prov["api_key"],
                 **({"AIGC-USER": prov["aigc_user"]} if prov.get("aigc_user") else {})},
        method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    el = round(time.time() - t, 1)
    if raw.lstrip().startswith("data:") or "\ndata:" in raw[:2000]:
        return parse_sse(raw), el
    return parse_nonstream(raw), el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("provider")
    ap.add_argument("out")
    ap.add_argument("ids")
    ap.add_argument("--variants", default="A,B,C,D")
    ap.add_argument("--maxt", type=int, default=16384)
    ap.add_argument("--answers", default="1", help="每 (题,变体) 重复次数")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()

    prov = PROV[a.provider]
    s0 = open(S0, encoding="utf-8").read()
    val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    ids = [x for x in a.ids.split(",") if x]
    jobs = [(iid, v, k) for iid in ids for v in a.variants.split(",") for k in range(int(a.answers))]

    lock = threading.Lock()
    fh = open(a.out, "a", encoding="utf-8")

    def run(job):
        iid, v, k = job
        it = val[iid]
        msgs = [{"role": "system", "content": m._build_system(s0)},
                {"role": "user", "content": m._build_user(it)}]
        body = {"model": prov["model"], "messages": msgs, "max_tokens": a.maxt, "temperature": 0.0}
        extra = dict(VARIANTS[v])
        body.update(extra)
        rec = {"provider": a.provider, "qid": iid, "variant": v, "k": k, "maxt": a.maxt,
               "payload_extra": extra, "gold": it["correct_choice"]["label"]}
        try:
            r, el = call(prov, body, a.timeout)
            ct = (r["usage"] or {}).get("completion_tokens")
            rc = (r["usage"] or {}).get("completion_tokens_details", {}).get("reasoning_tokens") if isinstance((r["usage"] or {}).get("completion_tokens_details"), dict) else None
            ev = m.math_evaluate(r["content"], it["correct_choice"], it["choices"])
            rec.update({"finish": r["finish"], "elapsed": el, "usage": r["usage"],
                        "ct": ct, "reason_tokens": rc,
                        "content_len": len(r["content"]), "content_head": r["content"][:200],
                        "reason_len": len(str(r["reasoning"])), "reason_head": str(r["reasoning"])[:200],
                        "reason_tail": str(r["reasoning"])[-200:] if r["reasoning"] else "",
                        "em": ev.get("em"), "pred": ev.get("predicted_label")})
        except Exception as e:  # noqa: BLE001
            rec.update({"err": str(e)[:400]})
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("qid", "variant", "finish", "ct", "reason_tokens",
                                                       "reason_len", "content_len", "em", "elapsed", "err")},
                             ensure_ascii=False), flush=True)

    sem = threading.Semaphore(int(a.parallel))

    def wrapped(job):
        with sem:
            run(job)

    ts = [threading.Thread(target=wrapped, args=(j,)) for j in jobs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    fh.close()


if __name__ == "__main__":
    main()
