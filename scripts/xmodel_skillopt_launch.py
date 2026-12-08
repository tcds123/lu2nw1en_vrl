#!/usr/bin/env python3
"""Pro/GLM SkillOpt launcher — injects model route/key + BudgetGuard hook (cross-run hard cap).

职责 (0 副作用直到真正调用 chat_target):
  1. 从 configs/models_aimp.local.yaml 读取该模型的 api_key/base_url/AIGC-USER → 仅注入本进程 env (不打印/不落盘)。
  2. 安装 qwen_backend 预算钩子: 每次真实 HTTP 尝试 (含重试) 前 BudgetGuard.reserve(); 超 cap 抛 BudgetExceeded 硬停。
  3. 校验预算提案 APPROVED → 用其 cap; 然后 exec skillopt scripts/train.py。

用法:
  python scripts/xmodel_skillopt_launch.py --model deepseek-v4-pro \
      --budget-proposal outputs/rq3/xmodel_budget_20261202/budget_xmodel_pro_skillopt.json \
      [-- <extra train.py args>]
"""
import argparse
import json
import os
import sys

import yaml

ROOT = "/data/zhuldz/lunwen"
SKILLOPT = "/data/zhuldz/skillopt"
sys.path.insert(0, ROOT + "/scripts")
sys.path.insert(0, SKILLOPT)

MODELS = {
    "deepseek-v4-pro": {"base_url": "https://aimpapi.midea.com/t-aigc/llm-openai-api", "aigc_user": ""},
    "deepseek-v4-flash": {"base_url": "https://aimpapi.midea.com/t-aigc/llm-openai-api", "aigc_user": ""},
    "glm-5.2": {"base_url": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1", "aigc_user": "midea"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--budget-proposal", required=True)
    ap.add_argument("--stage", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("extra", nargs="*", help="extra args passed through to scripts/train.py (after --)")
    args, passthrough = ap.parse_known_args()
    # extra (after --) 落进 args.extra (位置参数); parse_known 的 passthrough 仅收未知 flag。
    # 两者合并 → 透传给 train.py。(--config ... 在 `--` 后会被 args.extra 吞掉)
    passthrough = list(args.extra) + list(passthrough)

    # 1. 预算提案必须 APPROVED
    pj = json.load(open(args.budget_proposal, encoding="utf-8"))
    if pj.get("status") != "APPROVED":
        raise SystemExit(f"预算提案未批准: {args.budget_proposal} status={pj.get('status')}")
    cap = int(pj["cap"])
    safe = args.model.replace(".", "_").replace("-", "_")
    stage = args.stage or f"xmodel_{safe}_skillopt"
    ledger = args.ledger or os.path.join(
        ROOT, "outputs/rq3", f"p0_xmodel_{safe}", "_budget", stage + ".jsonl")

    # 2. 注入 route/key (仅本进程 env, 不打印)
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"][args.model]
    reg = MODELS[args.model]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = reg["base_url"]
    if reg["aigc_user"]:
        os.environ["QWEN_CHAT_AIGC_USER"] = reg["aigc_user"]
    # 注意: SkillOpt 配置 model 段不设 qwen_chat_api_key/base_url → trainer 的
    # configure_qwen_chat 对 route/key 为 no-op, 故上面注入的 env 生效 (config 文件不含 key)。
    # 两模型各自独立进程 → env 不互相覆盖。
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    # 服务端强制 thinking 的端点 (glm-5.2 / pro) 对未设 AIGC-USER 的 glm 可能被限流;
    # Pro 的 aigc_user 为空 (保持与 S₀ 一致, 不发 AIGC-USER 头)。
    if not reg["aigc_user"]:
        os.environ.pop("QWEN_CHAT_AIGC_USER", None)

    # 2b. 流式传输补丁 (B): PRO_SKILLOPT_STREAM=1 / GLM_SKILLOPT_STREAM=1 时启用。
    #     纯传输层, 不改解码/温度/模型/max_tokens (公平口径不变)。
    stream_flag = {"deepseek-v4-pro": "PRO_SKILLOPT_STREAM",
                   "deepseek-v4-flash": "PRO_SKILLOPT_STREAM",
                   "glm-5.2": "GLM_SKILLOPT_STREAM"}.get(args.model, "")
    if stream_flag and os.environ.get(stream_flag) == "1":
        from xmodel_skillopt_patch_stream import install_stream_patch  # noqa: E402
        install_stream_patch()
        print(f"[stream] enabled via {stream_flag}=1", flush=True)

    # 2c. GLM 服务端 thinking 关闭 (#182): 与 S₀ runner / GLM Evolver 同口径。
    #     skillopt 的 _post_chat_completion_stream 在 enable_thinking=False 时同样会**省略**
    #     chat_template_kwargs → 网关走 server_default(glm-5.2 开思考) → content-starvation。
    #     必须在 stream patch **之后**安装 (该流式函数 body=dict(payload) 忠实转发, 故此处注入
    #     的 chat_template_kwargs 会进到出站 body)。仅对 glm-5.2 生效, Pro 零影响。
    if args.model == "glm-5.2":
        import glm_thinking_off_patch  # noqa: E402
        qb_mod = __import__("skillopt.model.qwen_backend", fromlist=["qwen_backend"])
        glm_thinking_off_patch.install(qb_mod, enable_thinking=False)
        print("[thinking-off] glm-5.2 chat_template_kwargs.enable_thinking=False installed", flush=True)

    # 3. 安装预算钩子
    from p0_budget_guard import BudgetGuard, BudgetExceeded  # noqa: E402
    import skillopt.model.qwen_backend as qb  # noqa: E402

    guard = BudgetGuard(ledger=ledger, cap=cap, stage=stage, proposal=args.budget_proposal)
    print(f"[budget] model={args.model} cap={cap} ledger={ledger} used={guard.used()}", flush=True)

    def hook(stage_name, role, attempt):
        try:
            guard.reserve(slot=f"{role}:{stage_name}", attempt=attempt)
        except BudgetExceeded as e:
            print(f"[BudgetExceeded] {e}", flush=True)
            raise  # 向上传播 → 训练器崩溃即停 (infra abort, 非模型失败)

    qb.set_budget_hook(hook)

    # 4. exec skillopt train.py (保留额外参数 — 用环境变量传入, 避免 sys.argv 污染)
    os.environ["SKILLOPT_LAUNCH_EXTRA"] = "\x1f".join(passthrough)  # \x1f (unit sep), 不能含 NUL
    os.environ["SKILLOPT_LAUNCH_MODEL"] = args.model
    # 子进程: 用 runpy 在 main 进程内跑 train.py (钩子随进程生效)
    train_path = os.path.join(SKILLOPT, "scripts/train.py")
    sys.argv = [train_path] + passthrough
    import runpy
    runpy.run_path(train_path, run_name="__main__")


if __name__ == "__main__":
    main()
