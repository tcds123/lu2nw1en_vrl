#!/usr/bin/env python3
"""#196 对照 runner (Pro SkillOpt arm): 把 skill 全文**拼进 user 前缀**而非 system role。

不修改系统 role 语义: system = evolver 默认欢迎语 (与 runner S0/evolver 同), user = "SKILL:\n<skill>\n\n<task>"。
其余参数与 `rq3_run_eval_test_s0.py` 完全一致 (cache/log 格式兼容)。供用户裁决"skill 注入位置"后使用。
仅征得用户批准前**不启动**。
"""
import os, sys, json, importlib.util, threading, time, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "/data/zhuldz/lunwen"
import argparse, yaml
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load_runner():
    spec = importlib.util.spec_from_file_location("tr_base", os.path.join(ROOT, "scripts/rq3_run_eval_test_s0.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--skill", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    tr = _load_runner()
    ev = tr._load_evolver()

    prov = yaml.safe_load(open(os.path.join(ROOT, "configs/models_aimp.local.yaml"), encoding="utf-8"))["providers"][a.model]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = prov["base_url"]
    os.environ["QWEN_CHAT_MODEL"] = a.model
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(a.max_tokens)
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_TIMEOUT_SECONDS"] = "600"
    sys.path.insert(0, os.path.join(ROOT, "baselines/skillopt"))
    qb = ev.qwen_backend

    skill = open(a.skill, encoding="utf-8").read()
    items = {str(it["id"]): it for it in ev.load_split(os.path.join(ROOT, "data/appsplus_seed42_boltonsplit"), "test", truncate=True)}
    cache = {}
    if os.path.exists(a.cache):
        cache = json.load(open(a.cache, encoding="utf-8"))
    todo = [iid for iid in items if iid not in cache]
    print(f"[user-prefix] todo={len(todo)}/{len(items)} (cache={len(cache)})", flush=True)
    lock = threading.Lock()
    log_path = a.cache.replace("_cache.json", "_userprefix.jsonl")

    def _one(iid):
        it = items[iid]
        system = "You are a helpful coding assistant."
        orig_user = ev._build_user(it)
        user = f"SKILL (apply when applicable):\n{skill}\n\nTASK:\n{orig_user}"
        orig_build = ev._build_user
        ev._build_user = lambda _it, _u=user: _u
        try:
            r = ev.run_one(it, skill, "tf_b")
        finally:
            ev._build_user = orig_build
        usage = qb.get_token_summary().get("tf_b", {})
        row = {"item_id": iid, "hard": int(r["hard"]), "ct": usage.get("completion_tokens"), "pt": usage.get("prompt_tokens"),
               "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), "fail_reason": str(r.get("fail_reason", ""))[:120]}
        with lock:
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            cache[iid] = r
            json.dump(cache, open(a.cache, "w"), ensure_ascii=False)
        return r

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, iid) for iid in todo]
        done = 0
        for f in as_completed(futs):
            done += 1; f.result()
            if done % 10 == 0: print(f"[user-prefix] {done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
