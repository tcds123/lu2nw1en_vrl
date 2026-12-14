#!/usr/bin/env python3
"""Pro Evolver Iter3 轮内恢复 (从 pidx=33/70 继续 forward, 不重跑 0..32)。

背景 (2026-12-08): Pro net_gate Evolver 在 Iter3 forward [33/70] 处被外部中断 (无 mid-forward
checkpoint)。引擎无逐题 forward checkpoint, 但 Iter3 forward 是**确定性的**:
  - 父 skill = Iter2 未 accept 后的 best_S = S₀; experience_pool = Iter2 落盘文本 (9733 chars)。
  - 覆盖式轮换 train_items 由 (seed, fail 池) 唯一确定。
  - rollout_group 逐题确定性 (固定 temp 列表, 无逐题采样)。
因此 Iter3 可由 Iter2-end 状态**确定性重建**: 对 pidx 0..32 跳过 API (经验为空串, 与"只跑成功
delta=0"等价, 无正 delta → merge 后仍为空), 对 pidx 33..69 真实 rollout + distill + B-eval。
已处理题与未处理题走同一代码路径, 经验池从 Iter2 落盘文本自然续接。

Iter1/Iter2 = phase done (不重开); Iter3 forward 完成后引擎照常落 skill_iter3.md / experience_iter3.md
/ iter3_state.json(pre_eval) → 新 #190 net_gate eval_net (派生墙钟, 内/外置阈值已解除倒挂)。

复用同名 launcher 的环境注入 (Pro route/key, 仅本进程 env, 不打印)。产物写入**既有 run 目录**
run_20261207_174036 (--resume_run), 不新建 run_<ts>, 不覆盖 Iter1/2 已 done 产物。
"""
import os
import sys
import importlib.util
import yaml

ROOT = "/data/zhuldz/lunwen"
PRO_BASE_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
ENGINE = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
OUT = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203"
RUN_DIR = ROOT + "/outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036"
SPLIT_DIR = ROOT + "/data/appsplus_seed42_boltonsplit"
S0 = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"

SKIP_N = 33            # pidx 0..32 已处理 (日志 [33/70] 659 完成), 从 pidx 33 起真实跑
ENV_WALLS = {"TF_RUN_ONE_WALL_SEC": "2400", "TF_EVAL_FUT_WALL_SEC": "2700"}


def _inject_pro_env():
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = PRO_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-pro"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    os.environ.update(ENV_WALLS)


def _load_engine():
    spec = importlib.util.spec_from_file_location("tf_evo_engine", ENGINE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    _inject_pro_env()
    eng = _load_engine()
    real_rg = eng.rollout_group

    # 等价"已跑成功 delta=0"的占位变体: distill 对空 delta 返回空串, 故经验池仍为空 (与"无正 delta
    # 被采纳"一致), 不产生 API。max()/print/iter_deltas 均正常。后续真实 pidx 走真 rollout_group。
    _stub = [{"delta": 0.0, "pass": 1.0, "resume_skip": True}]

    state = {"qd": 0}

    def wrapped_rollout_group(item, *a, **kw):
        state["qd"] += 1
        qi = state["qd"] - 1
        if qi == 0:
            print(f"[resume-iter3] Iter3 forward: 跳过 pidx 0..{SKIP_N - 1} (已处理, 0 API) → "
                  f"从 pidx {SKIP_N} 真实续跑; Iter1/2 已 done 跳过", flush=True)
        if qi < SKIP_N:
            return f"{item.get('id')} [resume-skip]", _stub
        print(f"[resume-iter3] pidx={qi} 真实 rollout qid={item.get('id')}", flush=True)
        return real_rg(item, *a, **kw)

    real_distill = eng.distill_experiences

    def wrapped_distill(problem, variants, *a, **kw):
        # 跳过题占位变体 → 直接返回空经验, 不走 distill (避免 KeyError 'skill' 且无 API)。
        # 真实 pidx 的 variants 含 skill/code/pass 等完整字段, 正常 distill。
        if variants and all(v.get("resume_skip") for v in variants):
            return ""
        return real_distill(problem, variants, *a, **kw)

    eng.rollout_group = wrapped_rollout_group
    eng.distill_experiences = wrapped_distill

    argv = [
        ENGINE,
        "--s0", S0,
        "--split_dir", SPLIT_DIR,
        "--s0_cache_train", os.path.join(OUT, "train_s0_cache.json"),
        "--s0_cache_val", os.path.join(OUT, "pro_val_s0_cache.json"),
        "--s0_cache_test", os.path.join(OUT, "_test_split_placeholder.json"),
        "--covering", "1",
        "--seed", "42",
        "--train_n", "70",
        "--iters", "3",
        "--g", "4",
        "--net_gate", "1",
        "--skip_test", "1",
        "--resume_run", RUN_DIR,
    ]
    print(f"[resume-iter3] run_dir={RUN_DIR} net_gate=1 skip_test=1 resume_run, walls={ENV_WALLS}", flush=True)
    sys.argv = argv
    eng.main()


if __name__ == "__main__":
    main()
