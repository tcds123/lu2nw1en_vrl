#!/usr/bin/env python3
"""Thinking 可用性门禁: S₀ 在 6 题 select 验证集上的完成率/正确率/截断率/推理 token。

用途: 用户验收标准 (≥4/6 可评分作答, ≥2/6 正确, 原生 thinking 证据, 无系统性解析异常)。
直接跑在这道 6 题上, 每请求保存全部字段 (含 reasoning tail 摘录), 不做任何去截断。
所有落盘记录同时用于后续 evolver 模式的 S0 cache 构建 (见 build_s0_cache_from_gate)。

用法:
  python scripts/thinking_s0_gate.py --provider deepseek-v3.2 --job D --out outputs/xmodel/thinkgate/v32_D_20261215.jsonl \
      --maxt 32768 [--rpm 20] [--ids ...] [--k 1]
job: 字段/模式名
  A 无字段 | B chat_template_kwargs.enable_thinking | C thinking.type=enabled | D reasoning_effort=high
  E thinking.type=enabled + stream | F reasoning_effort=medium | N 显式 thinking.type=disabled (仅 GLM NB probe)
"""
import argparse, json, os, sys, threading, time
import urllib.request
import yaml

ROOT = "/data/zhuldz/lunwen"
PROV = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
GATE6 = "202602:41,202512:25,202602:10,202602:16,202512:16,202602:6"
JOBS = {
    "A": {},
    "B": {"chat_template_kwargs": {"enable_thinking": True}},
    "C": {"thinking": {"type": "enabled"}},
    "D": {"reasoning_effort": "high", "stream": True},
    "E": {"thinking": {"type": "enabled"}, "stream": True},
    "F": {"reasoning_effort": "medium"},
    "N": {"thinking": {"type": "disabled"}, "chat_template_kwargs": {"enable_thinking": False}, "stream": True},
}

sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
import tf_global_v2_math as m  # noqa: E402


class Limiter:
    def __init__(self, rpm):
        self.interval = 60.0 / max(1, rpm)
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


def parse(raw):
    if raw.lstrip().startswith("data:") or "\ndata:" in raw[:3000]:
        cp, rp, fr, u = [], [], None, {}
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
                u = j["usage"]
            for c in j.get("choices") or []:
                fr = c.get("finish_reason") or fr
                dl = c.get("delta") or {}
                if dl.get("reasoning_content"):
                    rp.append(dl["reasoning_content"])
                if dl.get("content"):
                    cp.append(dl["content"])
        return "".join(cp), "".join(rp), fr, u
    j = json.loads(raw)
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return (msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "",
            ch.get("finish_reason"), j.get("usage") or {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maxt", type=int, default=32768)
    ap.add_argument("--rpm", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--ids", default=GATE6)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--s0", default=S0)
    a = ap.parse_args()

    prov = PROV[a.provider]
    base = prov["base_url"].rstrip("/")
    url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    s0 = open(a.s0, encoding="utf-8").read()
    val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    ids = [x for x in a.ids.split(",") if x]
    missing = [x for x in ids if x not in val]
    if missing:
        raise SystemExit(f"ids not in val split: {missing}")
    lim, lock = Limiter(a.rpm), threading.Lock()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fh = open(a.out, "a", encoding="utf-8")
    sem = threading.Semaphore(a.parallel)

    def run(iid, k):
        with sem:
            it = val[iid]
            body = {"model": prov["model"], "temperature": 0.0, "max_tokens": a.maxt,
                    "messages": [{"role": "system", "content": m._build_system(s0)},
                                 {"role": "user", "content": m._build_user(it)}]}
            body.update(JOBS[a.job])
            rec = {"provider": a.provider, "job": a.job, "qid": iid, "k": k, "maxt": a.maxt,
                   "sent_extra": JOBS[a.job], "gold": it["correct_choice"]["label"],
                   "skill_hash": "68571cb2a6", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + prov["api_key"]}
            if prov.get("aigc_user"):
                headers["AIGC-USER"] = prov["aigc_user"]
            for attempt in range(4):
                t = time.time()
                try:
                    lim.wait()
                    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
                                                 headers=headers, method="POST")
                    raw = urllib.request.urlopen(req, timeout=a.timeout).read().decode("utf-8", "replace")
                    content, reason, fr, u = parse(raw)
                    ev = m.math_evaluate(content, it["correct_choice"], it["choices"])
                    rec.update({"finish": fr, "content": content, "reason": reason, "usage": u,
                                "ct": (u or {}).get("completion_tokens"),
                                "content_len": len(content), "reason_chars": len(reason),
                                "reason_head": reason[:300], "reason_tail": reason[-300:],
                                "em": ev.get("em"), "pred": ev.get("predicted_label"),
                                "elapsed": round(time.time() - t, 1),
                                "sent_keys": sorted(kk for kk in body if kk not in ("model", "messages", "temperature", "max_tokens")),
                                "attempt": attempt})
                    rec.pop("err", None)
                    break
                except Exception as e:  # noqa: BLE001
                    rec.update({"err": f"{type(e).__name__}: {str(e)[:250]}", "attempt": attempt,
                                "elapsed": round(time.time() - t, 1)})
                    time.sleep(min(60, 3 * (attempt + 1) ** 2))
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(json.dumps({x: rec.get(x) for x in ("qid", "job", "finish", "ct", "reason_chars",
                                                          "content_len", "em", "elapsed", "err")}, ensure_ascii=False), flush=True)

    ts = [threading.Thread(target=run, args=(i, k)) for i in ids for k in range(a.k)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    fh.close()


if __name__ == "__main__":
    main()
