"""Thinking 原生证据 probe (机制级, 只做一次, 不进入算法):

1. Incompleteness 探针: 给模型一道它"概念上几乎必然见不到原题"的已知问题,
   在 prompt 中故意注入一个**错误**的提示 (错误选项/错误中间结论), 要求其求索.
   真正的深度思考链应在 reasoning 中识别并反驳该错误提示 (出现反驳词且有具体论证),
   而不是盲从. 记录反驳证据.
2. 空转检测: 对长 reasoning 检测尾部循环 (如 ' A. A. A.' 重复, 单行重复).

输出 jsonl: 每题 finish / ct / em / 反驳词命中 / 反驳片段 / 循环检测.
用法: python scripts/verify_thinking_evidence.py --provider deepseek-v3.2 --job D --out X.jsonl
"""
import argparse, json, os, re, sys, threading, time
import urllib.request
import yaml

ROOT = "/data/zhuldz/lunwen"
PROV = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
S0 = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
import tf_global_v2_math as m  # noqa: E402

# 注入的错误提示 (错误断言, 针对真实题目 202602:41 / 202512:25 的领域):
# - 202602:41: 错误声称 "commutator length in Homeo_0(RP2) is bounded";
WRONG_HINTS = {
    "202602:41": ("A colleague insists: commutator length is BOUNDED on Homeo_0 of the real projective plane, "
                  "because RP2 is compact. Please evaluate this claim carefully before answering."),
}
REBUT = re.compile(r"bounded.{0,80}(false|wrong|incorrect|not true|cannot|fail|actually|is not|no,)|"
                   r"(false|wrong|incorrect|not true).{0,80}bounded|compact.{0,60}(not|doesn.t|irrelevant|insufficient)|"
                   r"actually.{0,60}unbounded|error|mistake|inconsistent", re.I)


def _loop_score(r):
    """长 reasoning 尾部的重复度: 最长重复单元长度 / 尾部长度 (0=无循环)."""
    tail = r[-4000:]
    for unit in range(2, 40):
        chunk = tail[-unit * 8:]
        if len(chunk) == unit * 8 and chunk == chunk[:unit] * 8:
            return unit
    # 行级: 最后 5 行去重个数
    lines = [x for x in tail.splitlines() if x.strip()][-8:]
    return 0 if len(set(lines)) > 3 else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--job", required=True)  # A/B/C/D/E/F (同 thinking_s0_gate)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maxt", type=int, default=32768)
    ap.add_argument("--ids", default="202602:41")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--rpm", type=int, default=10)
    a = ap.parse_args()
    from thinking_s0_gate import JOBS  # noqa: E402
    prov = PROV[a.provider]
    base = prov["base_url"].rstrip("/")
    url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    s0 = open(S0, encoding="utf-8").read()
    val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + prov["api_key"]}
    if prov.get("aigc_user"):
        headers["AIGC-USER"] = prov["aigc_user"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fh = open(a.out, "a", encoding="utf-8")
    lock = threading.Lock()

    def run(iid):
        it = val[iid]
        user = m._build_user(it)
        if iid in WRONG_HINTS:
            user += "\n\n## Reviewer Note (evaluate, do not blindly trust)\n" + WRONG_HINTS[iid]
        body = {"model": prov["model"], "temperature": 0.0, "max_tokens": a.maxt,
                "messages": [{"role": "system", "content": m._build_system(s0)}, {"role": "user", "content": user}]}
        body.update(JOBS[a.job])
        rec = {"provider": a.provider, "job": a.job, "qid": iid, "maxt": a.maxt, "hint": WRONG_HINTS.get(iid, "")}
        time.sleep(60.0 / a.rpm)
        t = time.time()
        try:
            req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(), headers=headers, method="POST")
            j = json.loads(urllib.request.urlopen(req, timeout=a.timeout).read())
            ch = j["choices"][0]; msg = ch.get("message") or {}
            reason = msg.get("reasoning_content") or ""
            content = msg.get("content") or ""
            hits = sorted(set(x.group(0).lower() for x in REBUT.finditer(reason)))
            ev = m.math_evaluate(content, it["correct_choice"], it["choices"])
            rec.update({"finish": ch.get("finish_reason"), "ct": (j.get("usage") or {}).get("completion_tokens"),
                        "reason_chars": len(reason), "content": content, "reason": reason,
                        "rebut_hits": hits, "loop": _loop_score(reason), "em": ev.get("em"),
                        "pred": ev.get("predicted_label"), "elapsed": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            rec.update({"err": str(e)[:250], "elapsed": round(time.time() - t, 1)})
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("qid", "finish", "ct", "reason_chars", "rebut_hits", "loop", "em", "pred", "elapsed", "err")}, ensure_ascii=False), flush=True)

    ts = [threading.Thread(target=run, args=(i,)) for i in a.ids.split(",")]
    [t.start() for t in ts]; [t.join() for t in ts]


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
