#!/usr/bin/env python3
"""Pro (deepseek-v4-pro) Evolver launcher — injects route/key + runs tf_skill_optimizer_appsplus.py.

公平口径:
  - 目标/优化器模型 = deepseek-v4-pro (经 Pro route, 不发 AIGC-USER, thinking=server_default —
    与 Pro S₀ runner 完全一致: 不注入 enable_thinking)。
  - split = boltonsplit (train785/val394/test2765, 排除 BAD_IDS)。
  - --s0_cache_train = Pro train785 S₀ cache (build_pool 产物, 已 agent_ok 滤净的 785 题)。
  - --s0_cache_val   = Pro val394 S₀ (list 形态, build_val 产物)。
  - --covering 1 (覆盖式轮换, 禁止退回固定截断)。

调用预算: 每 iter delta = g × train_n (proposals rq3 链) + val 路由 rescue 调用。
train_n/g/iters 由命令行传入, 遵循已批准覆盖式轮换协议。

用法:
  python scripts/xmodel_evolver_pro_launch.py \
      [--train-n N] [--iters T] [--g G] [-- <extra tf_skill_optimizer args>]
"""
import argparse
import os
import sys
import runpy
import yaml

ROOT = "/data/zhuldz/lunwen"
PRO_BASE_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
OUT = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"
S0 = ROOT + "/data/appsplus_seed42_boltonsplit/_s0"  # 占位: 下面从已有 S0 skill 取


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=70)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--g", type=int, default=4)
    # S₀ skill = 共享 scaffold (skillopt initial.md), Pro/GLM/Flash 同款, 与 S₀ 评测一致性。
    ap.add_argument("--s0", default="/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md")
    ap.add_argument("extra", nargs="*")
    args, passthrough = ap.parse_known_args()

    # 1. 注入 Pro route/key (仅本进程 env, 不打印/不落盘)
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = PRO_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-pro"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)   # Pro 不发 AIGC-USER
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    # TARGET/OPTIMIZER 走 qwen_chat
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"

    # 2. 组装 Evolver argv
    if not os.path.exists(args.s0):
        raise SystemExit(f"S0 skill 缺失: {args.s0}")
    evolver = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
    argv = [
        evolver,
        "--s0", args.s0,
        "--split_dir", SPLIT_DIR,
        "--s0_cache_train", os.path.join(OUT, "train_s0_cache.json"),
        "--s0_cache_val", os.path.join(OUT, "pro_val_s0_cache.json"),
        "--s0_cache_test", os.path.join(OUT, "_test_split_placeholder.json"),
        "--covering", "1",
        "--seed", "42",
        "--train_n", str(args.train_n),
        "--iters", str(args.iters),
        "--g", str(args.g),
        "--out_dir", OUT,
    ] + passthrough

    print(f"[evolver-launch] Pro model=deepseek-v4-pro route={PRO_BASE_URL} (aigc_user=none, thinking=server_default)", flush=True)
    print(f"[evolver-launch] split=boltonsplit train_n={args.train_n} iters={args.iters} g={args.g} covering=1", flush=True)
    print(f"[evolver-launch] out_dir={OUT}", flush=True)
    sys.argv = argv
    runpy.run_path(evolver, run_name="__main__")


if __name__ == "__main__":
    main()
