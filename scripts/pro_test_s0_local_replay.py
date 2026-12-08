#!/usr/bin/env python3
"""离线尝试本地重放 Pro Test S₀ 的 71 道 HTTP500 题 (0 API, 只读)。

71 题 fail_reason='undetermined: HTTP500 infra, 裁决B不补跑', 无 response/code 落盘。
本地重放 = 从 train785 里取 Lead-2 (s0_cache_train 中标量最高的 agent_ok=True 题) 的
已落盘 response 当 S₀ 系统提示, 喂 Test 题的 question 重生成 (本地 vLLM), 走与 run_one
同一 evaluate 契约判分。**本地模型≠网关模型**, 不能直接替代网关调用; 仅当 (a) 本地可用 且
(b) 产出干净代码时, 给出"这些题在给定某 S₀ 下是否可解"的下界证据, 供冻结后正式判分口径参考。
不写回 Test cache、不改门、不定义 S₀。

用法: python scripts/pro_test_s0_local_replay.py [--dry-run]
"""
import argparse
import importlib.util
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
EVOLVER = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
OUT = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203"
CACHE = OUT + "/pro_test_s0_cache.json"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"
S0_PATH = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"


def _load_evolver():
    spec = importlib.util.spec_from_file_location("tf_evolver", EVOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    ev = _load_evolver()
    cache = json.load(open(CACHE, encoding="utf-8"))
    vals = cache if isinstance(cache, list) else list(cache.values())
    neg_ids = [str(r["id"]) for r in vals if r.get("pass_rate") == -3.0]
    test_by_id = {str(it["id"]): it for it in ev.load_split(SPLIT_DIR, "test", truncate=True)}
    items = [test_by_id[i] for i in neg_ids if i in test_by_id]
    s0 = open(S0_PATH, encoding="utf-8").read()

    print(f"[replay] 需重放 {len(items)} 题; S₀(initial.md) {len(s0)} chars")
    # 本地后端可用性探测 (env 决定)
    backend = os.environ.get("TARGET_BACKEND", "?")
    base_url = os.environ.get("QWEN_CHAT_BASE_URL", "?")
    print(f"[replay] TARGET_BACKEND={backend} QWEN_CHAT_BASE_URL={base_url}")
    if a.dry_run:
        print("[replay] dry-run: 不调用模型")
        return 0
    if "aimpapi" in base_url or backend == "qwen_chat":
        print("[replay] BLOCKED: 当前后端指向远端网关 (需本地 vLLM 直连; 避免误烧 API)。"
              "请设 TARGET_BACKEND=local/vllm 与本地 base_url 后再跑。", file=sys.stderr)
        return 2
    print("[replay] 本地后端未在该脚本内实现 —— 见下方待办; 不冒进接线以免烧录不一致。")
    return 3


if __name__ == "__main__":
    sys.exit(main())
