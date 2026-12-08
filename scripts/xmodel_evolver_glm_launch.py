#!/usr/bin/env python3
"""GLM (glm-5.2) Evolver launcher — 注入 GLM route/key + 流式补丁 + 跑 tf_skill_optimizer_appsplus.py.

公平口径 (与 Pro 对称):
  - 目标/优化器模型 = glm-5.2 (aimp-glm/v1, thinking=server_default, temp 0, max 16384)。
  - 生成配置走 **流式** (用户 2026-12-04 批准 B/C): 长思考题非流式下 read 超时 → infra。
    --stream-flag 1=流式16384 (默认); 若 16384 持续不可用则 --max-tokens 8192 仍流式。
    纯传输层, 输出分布等价, 不改模型/解码/温度/thinking。
  - split = boltonsplit (与 Pro 同: train785/val394/test2765)。
  - --s0_cache_train = GLM train785 S₀ (finalize 产物 dict id->row)。
  - --s0_cache_val   = GLM val394 S₀ (list 形态)。
  - --net_gate 1 + --skip_test 1 (gating-only, 不用 Test); --covering 1。
  - 流式安装**必须**在本 launcher 内, 因 evolver runpy 后才 import qwen_backend。故此处先 import
    qwen_backend 安装 patch, 再 runpy evolver —— evolver 内部再 import 拿到的是同一 module 对象 (已 patch)。

用法:
  python scripts/xmodel_evolver_glm_launch.py --s0-train A --s0-val B --out_dir C \
      [--train-n N --iters T --g G --max-tokens 16384 ...]
"""
import argparse
import os
import sys
import runpy
import yaml

ROOT = "/data/zhuldz/lunwen"
SKILLOPT = "/data/zhuldz/skillopt"
GLM_BASE_URL = "https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"
EVOLVER = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=70)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--s0", default="/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md")
    ap.add_argument("--s0-train", required=True, help="GLM train785 S₀ cache (dict id->row)")
    ap.add_argument("--s0-val", required=True, help="GLM val394 S₀ cache (list)")
    ap.add_argument("--out_dir", required=True, help="新实验输出根目录 (不覆盖历史 run)")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--rpm", type=int, default=8)
    ap.add_argument("--burst", type=int, default=1)
    ap.add_argument("extra", nargs="*")
    args = ap.parse_args()

    # 重组 forward: 只保留 evolver 专有 flag (launcher-owned 不重复传)。
    _LAUNCHER_OWNED = {"--train-n", "--iters", "--g", "--s0", "--s0-train", "--s0-val",
                       "--out_dir", "--max-tokens", "--rpm", "--burst"}
    _raw = sys.argv[1:]
    passthrough = []
    _i = 0
    while _i < len(_raw):
        _tok = _raw[_i]
        if _tok.startswith("--") and _tok not in _LAUNCHER_OWNED:
            passthrough.append(_tok)
            if _i + 1 < len(_raw) and not _raw[_i + 1].startswith("-"):
                passthrough.append(_raw[_i + 1])
                _i += 1
        _i += 1

    # 1. 注入 GLM route/key (仅本进程 env, 不打印/不落盘)
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["glm-5.2"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = GLM_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "glm-5.2"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(args.max_tokens)
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"   # → server_default thinking
    os.environ["QWEN_CHAT_MAX_RPM"] = str(args.rpm)
    os.environ["QWEN_CHAT_BURST"] = str(args.burst)
    os.environ.setdefault("QWEN_CHAT_TIMEOUT_SECONDS", "600")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"

    # 2. 安装流式补丁: evolver runpy 前先 import qwen_backend 并 patch, evolver 内 import 复用同对象。
    sys.path.insert(0, SKILLOPT)
    sys.path.insert(0, ROOT + "/scripts")
    from skillopt.model import qwen_backend  # noqa: E402
    import qwen_stream_patch  # noqa: E402
    qwen_stream_patch.install(qwen_backend, enabled=True)
    # 关闭 GLM 服务端 thinking (#182): env QWEN_CHAT_ENABLE_THINKING=false 在 HTTP 体里**省略**
    # 字段 → 网关回退 server_default(thinking ON) → content-starvation。必须在流式补丁**之后**
    # 安装 (流式分支直调 _stream_post 绕过内层), 强制请求体 chat_template_kwargs.enable_thinking=false。
    import glm_thinking_off_patch  # noqa: E402
    glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
    # 目标/优化器侧高频调用必须走 payload.stream=True 才能触发流式; _chat_messages_impl 硬写
    # "stream": False。包一层在. install 之后: 把出站 payload 的 stream 强置 True (仅当 router 是本 процесс)。
    if not getattr(qwen_backend, "_glm_stream_forced", False):
        _orig_post = qwen_backend._post_chat_completion
        def _force_stream(payload, timeout, config):
            if isinstance(payload, dict) and payload.get("stream") is not True:
                payload = dict(payload, stream=True)
            return _orig_post(payload, timeout, config)
        qwen_backend._post_chat_completion = _force_stream
        qwen_backend._glm_stream_forced = True
    assert getattr(qwen_backend, "_stream_patched", False), "stream patch 未生效"

    if not os.path.exists(args.s0):
        raise SystemExit(f"S0 skill 缺失: {args.s0}")
    for p in (args.s0_train, args.s0_val):
        if not os.path.exists(p):
            raise SystemExit(f"S₀ cache 缺失: {p}")

    # Issue #183 次生修复: --skip_test 1 下 evolver 仍会 open(--s0_cache_test) 做加载/D5 重建,
    # 但该占位文件无任何组件创建 → 首启 FileNotFoundError。此处自行写合法空 dict {};

    # test 块在 skip_test=1 下跳过 (L1601), 缺失 test id 由 evolver L1369 自动注入占位行, 不消费。
    os.makedirs(args.out_dir, exist_ok=True)
    _test_placeholder = os.path.join(args.out_dir, "_test_split_placeholder.json")
    if not os.path.exists(_test_placeholder):
        with open(_test_placeholder, "w", encoding="utf-8") as _f:
            _f.write("{}")

    argv = [
        EVOLVER,
        "--s0", args.s0,
        "--split_dir", SPLIT_DIR,
        "--s0_cache_train", args.s0_train,
        "--s0_cache_val", args.s0_val,
        "--s0_cache_test", _test_placeholder,
        "--covering", "1",
        "--seed", "42",
        "--train_n", str(args.train_n),
        "--iters", str(args.iters),
        "--g", str(args.g),
        "--net_gate", "1",
        "--skip_test", "1",
        "--out_dir", args.out_dir,
    ] + passthrough

    print(f"[glm-launch] model=glm-5.2 route={GLM_BASE_URL} stream=on max_tokens={args.max_tokens} "
          f"rpm={args.rpm} burst={args.burst}", flush=True)
    print(f"[glm-launch] split=boltonsplit train_n={args.train_n} iters={args.iters} g={args.g} "
          f"covering=1 net_gate=1 skip_test=1", flush=True)
    print(f"[glm-launch] out_dir={args.out_dir}", flush=True)
    sys.argv = argv
    runpy.run_path(EVOLVER, run_name="__main__")


if __name__ == "__main__":
    main()
