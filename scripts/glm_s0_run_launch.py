#!/usr/bin/env python3
"""GLM S₀ runner 启动器 — 从 configs/models_aimp.local.yaml 读 key 注入 env, exec runner。
key **仅内存**, 不打印/不落盘/不写进本文件。

用法 (train785):
  python scripts/glm_s0_run_launch.py --which train --out-dir outputs/rq3/glm-5.2-s0-v2 \
      [--train-n 785 --max-tokens 16384 --rpm 8 --workers 2 --seed-cache ...]
用法 (val394):
  python scripts/glm_s0_run_launch.py --which val --out-dir outputs/rq3/glm-5.2-s0-v2 ...
"""
import argparse
import os
import sys
import yaml

ROOT = "/data/zhuldz/lunwen"
GLM_BASE_URL = "https://aimpapi.midea.com/t-aigc/aimp-glm/v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["train", "val"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-n", type=int, default=785)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--rpm", type=int, default=8)
    ap.add_argument("--burst", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed-cache", default="")
    ap.add_argument("--only-ids", default="", help="逗号分隔; 仅评这些题 (工程验证/续跑)")
    ap.add_argument("--thinking-off", action="store_true",
                    help="关闭 GLM 服务端思考 (请求体 enable_thinking=False); 默认关")
    ap.add_argument("--no-thinking-off", dest="thinking_off", action="store_false")
    ap.set_defaults(thinking_off=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["glm-5.2"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]  # 仅内存

    common = ["--model", "glm-5.2", "--base-url", GLM_BASE_URL, "--stream", "1",
              "--max-tokens", str(a.max_tokens), "--rpm", str(a.rpm),
              "--burst", str(a.burst), "--workers", str(a.workers), "--out-dir", a.out_dir]
    if a.thinking_off:
        common += ["--thinking-off"]
    if a.only_ids:
        common += ["--only-ids", a.only_ids]
    if a.seed_cache:
        common += ["--seed-cache", a.seed_cache]
    if a.dry_run:
        common += ["--dry-run"]

    if a.which == "train":
        argv = ["scripts/rq3_a_s0_train.py", "--train-n", str(a.train_n)] + common
    else:
        argv = ["scripts/rq3_b_eval_val.py", "--val-full"] + common
    os.execvp(sys.executable, [sys.executable] + argv)


if __name__ == "__main__":
    main()
