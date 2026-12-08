#!/usr/bin/env python3
"""轻量 Thinking / 预算 probe (2026-12-08, 用户批准)。

目的: 验证 **配置与工程可行性**, 不做性能 A/B、不重建基线、不改冻结配置、不重跑 Evolver。
用少量预先固定的 Train/Validation 题, 原始 HTTP 直发 (绕过 qwen_backend 的 omit 逻辑与任何本地 min 钳),
逐次记录: 实际 HTTP 参数 / reasoning_content / content / finish_reason / usage / 代码完整性。

验证清单 (对应 user 4 问):
  A. Flash / Pro 服务端 Thinking 真实状态 —— 同样 payload 分别 (a) 不带 thinking 字段 (server_default),
     (b) 显式 enable_thinking=false, (c) 显式 enable_thinking=true。看 reasoning_content 是否出现。
  B. GLM 显式 enable_thinking=true 是否生效 —— 诚实开启时 reasoning>0 且 budget 不被静默截断。
  C. 预算 32768 / 65536 是否被服务端真正接受 —— 发大预算, 看 finish_reason (看是否 length 在 < 请求 budget,
     说明被静默截断) 与 usage.completion_tokens。

安全: key 仅从 configs/models_aimp.local.yaml 读, 不打印/不写盘。每模型默认 3 题 × 若干模式, 低量 (~20 calls)。
不动 PID 10556 / 107221 (本进程独立, rpm 限速, 不共享它们的 worker)。

用法:
  python scripts/rq3_thinking_budget_probe.py --models flash,pro,glm --n 2 --out outputs/rq3/probe_thinking_budget.jsonl
  python scripts/rq3_thinking_budget_probe.py --models glm --big-budget 1        # 专测 32768/65536
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import urllib.request

import yaml

ROOT = "/data/zhuldz/lunwen"
SPLIT_CAPPED = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"   # Pro/Flash Test 口径
SPLIT_BOLTON = "/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit"  # GLM 口径
S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"

# route/是否发 AIGC-USER: 与 xmodel_skillopt_launch.py MODELS 表一致
ROUTES = {
    "flash": {"prov": "deepseek-v4-flash", "model": "deepseek-v4-flash", "aigc_user": ""},
    "pro":   {"prov": "deepseek-v4-pro",   "model": "deepseek-v4-pro",   "aigc_user": ""},
    "glm":   {"prov": "glm-5.2",           "model": "glm-5.2",           "aigc_user": "midea"},
}


def _load_evolver():
    spec = importlib.util.spec_from_file_location(
        "ev", ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _extract_code(text: str) -> str:
    """从回复里抽第一段 ```python/``` 代码块 (与评测器同口径的粗提取)。"""
    if not text:
        return ""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def _code_complete(code: str) -> dict:
    """代码完整性 (工程层, 不执行): 非空 + Python 语法可解析。"""
    if not code.strip():
        return {"empty": True, "parses": False, "chars": 0}
    try:
        compile(code, "<probe>", "exec")
        return {"empty": False, "parses": True, "chars": len(code)}
    except SyntaxError as e:
        return {"empty": False, "parses": False, "chars": len(code), "syntax_err": str(e)[:120]}


def _build_messages(ev, item, s0):
    return [
        {"role": "system", "content": ev._build_system(s0)},
        {"role": "user", "content": ev._build_user(item)},
    ]


def _call(url, key, model, messages, max_tokens, thinking_mode, aigc_user, timeout=900):
    """原始 HTTP 调用。thinking_mode ∈ {server_default, off, on}。返回规范记录。"""
    body = {"model": model, "messages": messages,
            "max_tokens": max_tokens, "stream": False, "temperature": 0.0}
    if thinking_mode == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "on":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    # server_default: 不发任何 thinking 字段
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if aigc_user:
        headers["AIGC-USER"] = aigc_user
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    rec = {"thinking_mode": thinking_mode, "req_max_tokens": max_tokens,
           "req_thinking_field": body.get("chat_template_kwargs", "<omitted>")}
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read())
        rec["latency_s"] = round(time.time() - t0, 1)
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = j.get("usage") or {}
        det = u.get("completion_tokens_details") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        code = _extract_code(content)
        rec.update({
            "status": "OK",
            "finish_reason": ch.get("finish_reason"),
            "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "reasoning_tokens": det.get("reasoning_tokens"),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "completion_tokens": u.get("completion_tokens"),
            "code": _code_complete(code),
        })
    except Exception as e:  # noqa: BLE001
        rec.update({"status": "FAIL", "latency_s": round(time.time() - t0, 1), "err": repr(e)[:300]})
    return rec


def _pick_items(ev, split_dir, split, n):
    items = ev.load_split(split_dir, split, truncate=True)
    # 固定取排序后前 n 个 id, 保证可复现 (用户: 预先固定题目)
    items = sorted(items, key=lambda it: int(it["id"]))[:n]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="flash,pro,glm")
    ap.add_argument("--n", type=int, default=2, help="每 (model,split) 固定题数")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--base-tokens", type=int, default=16384)
    ap.add_argument("--big-budget", type=int, default=0, help="1=额外测 32768 与 65536 (仅 thinking 模式见下)")
    ap.add_argument("--modes", default="", help="覆盖默认 thinking 模式, 逗号分隔: server_default,off,on")
    ap.add_argument("--out", default=ROOT + "/outputs/rq3/probe_thinking_budget.jsonl")
    ap.add_argument("--sleep", type=float, default=2.0, help="每请求间隔 (秒), 低量避让运行实验")
    args = ap.parse_args()

    creds = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml"))["providers"]
    s0 = open(S0_SKILL, encoding="utf-8").read()
    ev = _load_evolver()

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fout = open(args.out, "a", encoding="utf-8")
    print(f"[probe] split={args.split} n={args.n} base_tokens={args.base_tokens} "
          f"big_budget={args.big_budget} out={args.out}", flush=True)

    n_calls = 0
    for mkey in args.models.split(","):
        mkey = mkey.strip()
        if mkey not in ROUTES:
            print(f"[skip] unknown model {mkey}"); continue
        rt = ROUTES[mkey]
        prov = creds[rt["prov"]]
        url = prov["base_url"].rstrip("/") + "/chat/completions"
        key = prov["api_key"]
        # GLM 用 boltonsplit (其实验口径), Flash/Pro 用 capped (其 Test 口径)
        split_dir = SPLIT_BOLTON if mkey == "glm" else SPLIT_CAPPED
        items = _pick_items(ev, split_dir, args.split, args.n)

        # 默认模式: 探服务端 thinking 实态用 server_default + off + on 三档
        modes = args.modes.split(",") if args.modes else ["server_default", "off", "on"]
        for it in items:
            msgs = _build_messages(ev, it, s0)
            for mode in modes:
                rec = _call(url, key, rt["model"], msgs, args.base_tokens, mode, rt["aigc_user"])
                rec.update({"model": mkey, "split": args.split, "item_id": it["id"],
                            "question_chars": len(it["question"])})
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                n_calls += 1
                print(f"  {mkey} id={it['id']} {mode:<14} "
                      f"finish={rec.get('finish_reason')} reason_c={rec.get('reasoning_chars')} "
                      f"content_c={rec.get('content_chars')} ct={rec.get('completion_tokens')} "
                      f"code={rec.get('code')} lat={rec.get('latency_s')}", flush=True)
                time.sleep(args.sleep)

            # 大预算探测 (只对每 split 第 1 题, thinking=on 与 off 各一次, 验证 server 是否接受 32768/65536)
            if args.big_budget and it is items[0]:
                for big in (32768, 65536):
                    for mode in ("on", "off"):
                        rec = _call(url, key, rt["model"], msgs, big, mode, rt["aigc_user"])
                        rec.update({"model": mkey, "split": args.split, "item_id": it["id"],
                                    "question_chars": len(it["question"]), "big_budget_probe": True})
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                        n_calls += 1
                        print(f"  {mkey} id={it['id']} BIG{big} {mode:<5} "
                              f"finish={rec.get('finish_reason')} reason_c={rec.get('reasoning_chars')} "
                              f"content_c={rec.get('content_chars')} ct={rec.get('completion_tokens')} "
                              f"status={rec.get('status')} lat={rec.get('latency_s')}", flush=True)
                        time.sleep(args.sleep)

    fout.close()
    print(f"[probe] done: {n_calls} calls → {args.out}", flush=True)


if __name__ == "__main__":
    main()
