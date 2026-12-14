#!/usr/bin/env python3
"""#196 注入位置 A/B 探针 (小规模, 固定 Val 题 + 冻结/当前 Skill)。

目的: 在**同一批 messages 结构**下只变 skill 注入位置 (system role vs user 前缀), 观察:
  - 服务端 usage (injected?) / 稳定性 / 真实输出;
  - 若 system=静默前缀时不再注入 → 说明注入与 system 内容/结构相关, 可恢复原协议。
不按分数选择协议; 小样本无显著差异 ≠ 等效。结果落 jsonl 供人工核查。

用法:
  python scripts/rq3_inject_ab_probe.py --skill <path> --ids 2009,2039 [--items <json>] [--repeats 2]
  --items: JSON 文件内含 list[{"id","question"}]; 缺省从 val/items.json 取科学题 (难度=函数签名题)。
其余 (eval/test 判分) 不做, 只记录输出与 usage。
"""
import argparse, datetime, json, os, re, sys, threading, time
import yaml

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, ROOT)

from skillopt.envs.appsplus.rollout import _build_system, _build_user  # noqa: E402

PRO_BASE = "https://aimpapi.midea.com/t-aigc/llm-openai-api"


def call(system, user, model, max_tokens, stream, timeout=300, retries=4):
    import requests
    key = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"][model]["api_key"]
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "stream": stream, "temperature": 0.0}
    last = None
    for a in range(retries):
        t0 = time.time()
        try:
            r = requests.post(PRO_BASE + "/chat/completions",
                              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                              json=body, timeout=timeout, stream=stream)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}: {r.text[:120]}"; time.sleep(5 * (a + 1)); continue
            if not stream:
                j = r.json()
                msg = j["choices"][0]["message"].get("content") or ""
                return {"ok": True, "ct": j.get("usage", {}).get("completion_tokens"),
                        "pt": j.get("usage", {}).get("prompt_tokens"), "content": msg,
                        "latency": round(time.time() - t0, 1), "finish": j["choices"][0].get("finish_reason")}
            out, usage, fin = [], None, None
            for line in r.iter_lines():
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        out.append(d["content"])
                    if ch.get("finish_reason"):
                        fin = ch["finish_reason"]
            txt = "".join(out)
            return {"ok": True, "ct": (usage or {}).get("completion_tokens"), "pt": (usage or {}).get("prompt_tokens"),
                    "content": txt, "latency": round(time.time() - t0, 1), "finish": fin}
        except Exception as e:
            last = f"{type(e).__name__}: {e}"[:160]; time.sleep(5 * (a + 1))
    return {"ok": False, "err": last}


def fences(txt):
    return re.findall(r"```(?:python)?\s*\n(.*?)```", txt or "", flags=re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True)
    ap.add_argument("--ids", default="", help="逗号分隔 item id")
    ap.add_argument("--items", default="", help="JSON list[{'id','question'}] (优先)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--stream", type=int, default=1)
    ap.add_argument("--modes", default="sys,user")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.items:
        items = json.load(open(a.items, encoding="utf-8"))
    else:
        allv = json.load(open(ROOT + "/data/appsplus_seed42_boltonsplit/val/items.json", encoding="utf-8"))
        by = {str(it["id"]): it for it in allv}
        items = [by[i] for i in a.ids.split(",") if i in by]
    skill = open(a.skill, encoding="utf-8").read()
    sys_full = _build_system(skill)
    tasks = [(it, _build_user(it)) for it in items]
    modes = a.modes.split(",")

    out = a.out or f"{ROOT}/outputs/rq3/_probe/_logs/inject_ab_{datetime.datetime.now(datetime.timezone.utc):%Y%m%d_%H%M%S}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    f = open(out, "a", encoding="utf-8")
    lock = threading.Lock()
    print(f"[ab] skill={a.skill} sys_chars={len(sys_full)} items={[str(i['id']) for i,_ in tasks]} modes={modes} repeats={a.repeats}→{out}", flush=True)

    def variant(mode, it, user):
        if mode == "sys":
            return sys_full, user
        if mode == "user":
            return "You are an expert competitive programmer solving stdin/stdout problems in Python.", f"SKILL:\n{skill}\n\n{user}"
        if mode == "sys_static":  # 历史 P0 静态 skill
            s = open(ROOT + "/outputs/rq3/deepseek-v4-pro/arm1/run_20261125_154821/tf_global_skill.md", encoding="utf-8").read()
            return _build_system(s), user
        raise ValueError(mode)

    def run(mode, it, user, rep):
        s, u = variant(mode, it, user)
        r = call(s, u, a.model, a.max_tokens, bool(a.stream))
        row = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), "item_id": str(it["id"]), "mode": mode,
               "rep": rep, "stream": bool(a.stream), "pt": r.get("pt"), "ct": r.get("ct"),
               "latency": r.get("latency"), "finish": r.get("finish"), "ok": r.get("ok"), "err": r.get("err"),
               "n_codeblocks": len(fences(r.get("content", ""))), "content": (r.get("content") or "")}
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
        print(f"  [{mode}] id={row['item_id']} rep={rep} ok={row['ok']} pt={row['pt']} ct={row['ct']} "
              f"lat={row['latency']} finish={row['finish']} code={row['n_codeblocks']} err={(row['err'] or '')[:70]}", flush=True)

    ths = []
    for mode in modes:
        for it, user in tasks:
            for rep in range(a.repeats):
                t = threading.Thread(target=run, args=(mode, it, user, rep)); t.start(); ths.append(t)
                if len([x for x in ths if x.is_alive()]) >= 4:
                    time.sleep(1)
    for t in ths:
        t.join()
    f.close()
    print(f"[ab] done → {out}", flush=True)


if __name__ == "__main__":
    main()
