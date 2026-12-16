#!/usr/bin/env python3
"""V3.2 Thinking 开关独立 HTTP 受控对照 (2026-12-15).

绕过所有 backend 封装, 直接 urllib POST, 逐条落盘出站 payload 与原始响应。
固定 6 道 select 题, 三组:
  A: 完全不带任何 thinking 相关字段
  B: reasoning_effort=high              (可选 --skip-b 复用已有协议一致结果)
  C: 显式关闭: 先试 thinking.type=disabled; 若被拒/无效再试 reasoning_effort=none; 都不行标 UNCONFIRMED

条件一致: model, route, S₀, _build_system/_build_user, 选项排列(seed 0), max_tokens=32768,
temperature=0.7, top_p 不发送 (与前序一致). 并发受限, 不扩大扫描.

用法:
  python scripts/diag_v32_thinking_http.py <out.jsonl> [--groups A,B,C] [--reps 1]
"""
import argparse, json, os, sys, time, threading
import urllib.request, urllib.error
import yaml

ROOT = "/data/zhuldz/lunwen"
PROV = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v3.2"]
URL = PROV["base_url"].rstrip("/") + "/chat/completions"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
ITEMS6 = ["202512:25", "202602:41", "202602:22", "202511:16", "202601:14", "202512:37"]
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
import tf_global_v2_math as m  # noqa: E402

GROUPS = {
    "A": {},
    "B": {"reasoning_effort": "high"},
    "C1": {"thinking": {"type": "disabled"}},
    "C2": {"reasoning_effort": "none"},
}


def post(body):
    hdrs = {"Content-Type": "application/json", "Authorization": "Bearer " + PROV["api_key"]}
    if PROV.get("aigc_user"):
        hdrs["AIGC-USER"] = PROV["aigc_user"]
    req = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(), headers=hdrs, method="POST")
    t = time.time()
    try:
        raw = urllib.request.urlopen(req, timeout=900).read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body_snippet": e.read().decode("utf-8", "replace")[:400], "elapsed": round(time.time() - t, 1)}
    el = round(time.time() - t, 1)
    if raw.lstrip().startswith("data:") or "\ndata:" in raw[:3000]:
        cp, rp, fr, usage = [], [], None, {}
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices") or []:
                fr = c.get("finish_reason") or fr
                dl = c.get("delta") or {}
                if dl.get("reasoning_content"):
                    rp.append(dl["reasoning_content"])
                if dl.get("content"):
                    cp.append(dl["content"])
        msg = {"content": "".join(cp), "reasoning_content": "".join(rp)}
        return {"finish": fr, "message": msg, "usage": usage, "elapsed": el}
    j = json.loads(raw)
    ch = (j.get("choices") or [{}])[0]
    return {"finish": ch.get("finish_reason"), "message": ch.get("message") or {}, "usage": j.get("usage") or {}, "elapsed": el}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--groups", default="A,B,C")
    ap.add_argument("--items", default=",".join(ITEMS6))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    s0 = open(S0).read()
    val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    val.update({str(i["id"]): i for i in m.load_split(SPLIT, "train", shuffle_seed=0)})
    items = a.items.split(",")
    groups = [g for g in a.groups.split(",") if g]
    fh = open(a.out, "a", encoding="utf-8")
    lock = threading.Lock()
    sem = threading.Semaphore(a.workers)

    def one(qid, g):
        with sem:
            it = val[qid]
            msgs = [{"role": "system", "content": m._build_system(s0)}, {"role": "user", "content": m._build_user(it)}]
            body = {"model": PROV["model"], "messages": msgs, "max_tokens": 32768, "temperature": 0.7}
            rec = {"qid": qid, "group": g, "gold": it["correct_choice"]["label"], "sent_extra": None}
            gname = g
            if g == "C":
                results = []
                for cn in ("C1", "C2"):
                    base = {k: v for k, v in body.items()}
                    base.update(GROUPS[cn])
                    r = post(base)
                    results.append({"variant": cn, "sent": GROUPS[cn], **r})
                    if r.get("finish") in ("stop",) and r.get("message", {}).get("content"):
                        break
                rec["c_variants"] = results
                r = results[-1]
                rec["actually_sent"] = results[-1].get("sent")
                gname = "C:" + results[-1]["variant"]
            else:
                body.update(GROUPS[g])
                rec["sent_extra"] = GROUPS[g]
                r = post(body)
            rec["group"] = gname
            if "http_error" in r:
                rec.update({"http_error": r["http_error"], "err_snippet": r.get("body_snippet")})
            else:
                msg = r.get("message") or {}
                reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
                content = msg.get("content") or ""
                ev = m.math_evaluate(content, it["correct_choice"], it["choices"])
                rec.update({"finish": r.get("finish"), "usage": r.get("usage"),
                            "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                            "reason_chars": len(reason), "content_chars": len(content),
                            "reason_head": reason[:200], "content": content,
                            "em": ev.get("em"), "pred": ev.get("predicted_label"), "elapsed": r.get("elapsed")})
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
                print(json.dumps({k: rec.get(k) for k in ("qid", "group", "finish", "completion_tokens", "reason_chars", "em", "elapsed", "http_error")}, ensure_ascii=False), flush=True)

    ts = [threading.Thread(target=one, args=(q, g)) for q in items for g in groups]
    [t.start() for t in ts]; [t.join() for t in ts]
    fh.close()


if __name__ == "__main__":
    main()
