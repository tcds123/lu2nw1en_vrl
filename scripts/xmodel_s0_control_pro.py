#!/usr/bin/env python3
"""裁决 12-09 第3条 A_soft / 第2条 对照: 生成 Pro 的 **val + test 无 skill S₀ 独立缓存** (逐题 soft+hard)。

目的:
  - val: 把 A_net (PID 74615) 已算的候选逐题结果与"无 skill 同题"并集 → 真实独立(候选 vs 无skill)净收益,
         并识别 **不可救集** (无 skill pass=1 的题, 任何 skill 改不动 hard) 与 soft 基线。
  - test: 冻结正式 test 的 S 口径基线 (无 skill), 供三方法配对比较 (测试结果不参与任何选择)。
协议: 与 run_one 完全相同 (_build_system("")→基础 S₀ 系统 + _build_user(item) + _evaluate_d5),
      墙钟 2400/2700 (与 run_one 同派生看门狗), 故与 net_gate 全量口径可比。
保序: 已有落盘 cache 的题跳过 (幂等, 不重跑)。
用法: python scripts/xmodel_s0_control_pro.py [--splits val,test] [--workers 8] [--tag default]
"""
import argparse, json, os, sys
sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, "/data/zhuldz/lunwen")

ROOT = "/data/zhuldz/lunwen"
ENGINE = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
SPLIT = ROOT + "/data/appsplus_seed42_boltonsplit"
OUTDIR = ROOT + "/outputs/rq3/_gate_study/s0_control_pro"
S0 = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"
ENV_WALLS = {"TF_RUN_ONE_WALL_SEC": "2400", "TF_EVAL_FUT_WALL_SEC": "2700"}


def _inject_pro_env():
    import yaml
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]          # 仅注入本进程 env, 不打印
    os.environ["QWEN_CHAT_BASE_URL"] = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-pro"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = "16384"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ.setdefault("QWEN_CHAT_MAX_RPM", "20")
    os.environ.setdefault("QWEN_CHAT_BURST", "2")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    os.environ.update(ENV_WALLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    _inject_pro_env()
    import importlib.util
    spec = importlib.util.spec_from_file_location("tf_evo_engine", ENGINE)
    E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)

    os.makedirs(OUTDIR, exist_ok=True)
    for sp in [x.strip() for x in a.splits.split(",") if x.strip()]:
        items = E.load_split(SPLIT, sp)
        cache_path = os.path.join(OUTDIR, f"s0_{sp}.json")
        # precompute_s0 已幂等 (存在即读盘); 但只重跑缺失/非法题:
        cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
        missing = [it for it in items if not (cache.get(str(it["id"]), {}).get("agent_ok") is True)]
        print(f"[s0ctrl:{sp}] items={len(items)} cache={len(cache)} missing/retry={len(missing)} walls={ENV_WALLS}", flush=True)
        if missing:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                futs = {ex.submit(E.run_one, it, "", f"tf_s0_{sp}"): str(it["id"]) for it in missing}
                for fut in as_completed(futs):
                    try:
                        r = fut.result(); cache[str(r["id"])] = r
                    except Exception as e:
                        print(f"[s0ctrl:{sp}] future-exc {e!r}", flush=True)
            json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        pr = [v.get("pass_rate") for v in cache.values() if isinstance(v.get("pass_rate"), (int, float)) and v["pass_rate"] >= 0]
        hard = sum(1 for v in cache.values() if v.get("hard") == 1 and v.get("agent_ok"))
        print(f"[s0ctrl:{sp}] DONE n={len(cache)} hard={hard} soft_sum={sum(pr):.2f} valid={len(pr)} "
              f"infra={len(cache)-len(pr)} → {cache_path}", flush=True)


if __name__ == "__main__":
    main()
