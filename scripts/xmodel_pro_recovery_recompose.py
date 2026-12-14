#!/usr/bin/env python3
"""#197 恢复: 用原版(入缓存)协议重做 Iter1/Iter2 候选的**候选选择与重组**, 不走旧 600s 墙钟产物。

- 评估协议 = 引擎原版 eval_net(S_new, cand_results=None): _build_system(skill)→system role, 派生墙钟 2400s。
- 候选 = 引擎 v1 compose_global_skill(s0_train, 该轮 experience) 现场重合成(与原轮同代码路径), 不改经验。
- 缓存 = **Pro S₀ 无 skill 缓存** pro_20261203/pro_val_s0_cache.json (394, live pass=294), 经引擎
  rebuild_fn_call_cache 做 D5 重建 (fn-call 用 S₀ 存储 response 重评, 0 新调用) → 394, S₀ pass=294。
  (原 run 盘上 s0_cache_val_d5.json 为 Tier-A 文本 S₀ 口径 pass=311, 不可作基座; 见 Issue #197a。)
- 与原轮唯一差异: 墙钟/重试正确 (原轮 _FUT_WALL=600 杀 319/390、284/390)。
用法: python scripts/xmodel_pro_recovery_recompose.py --iters 1,2 [--workers 8]
落盘: <REC>/iter{t}/{skill_iter{t}.md,net_val_iter{t}.jsonl,iter{t}_state.json,recompose_meta.json}
"""
import argparse, json, os, sys
sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, "/data/zhuldz/lunwen")

ROOT = "/data/zhuldz/lunwen"
ENGINE = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
SRC_RUN = ROOT + "/outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036"
REC = ROOT + "/outputs/rq3/_recovery/pro_restart_174036_recompose"
S0_PRO = ROOT + "/outputs/rq3/xmodel_evolver_pro_20261203/pro_val_s0_cache.json"
SPLIT = ROOT + "/data/appsplus_seed42_boltonsplit"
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
    ap.add_argument("--iters", default="1,2")
    a = ap.parse_args()
    _inject_pro_env()
    import importlib.util
    spec = importlib.util.spec_from_file_location("tf_evo_engine", ENGINE)
    E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)

    s0 = open(S0, encoding="utf-8").read().strip() if os.path.exists(S0) else E.S0_SKILL_CONTENT
    val_items = E.load_split(SPLIT, "val")
    wd = os.path.join(REC, "_cache_work")
    os.makedirs(wd, exist_ok=True)
    raw_cache = os.path.join(wd, "pro_val_s0_raw.json")
    if not os.path.exists(raw_cache):
        json.dump(json.load(open(S0_PRO, encoding="utf-8")), open(raw_cache, "w", encoding="utf-8"), ensure_ascii=False)
    work_cache = os.path.join(wd, "s0_cache_val_d5_pro.json")
    s0_cache_val, d5stat = E.rebuild_fn_call_cache(raw_cache, val_items, work_cache, stage="tf_s0_val_fn_pro")
    print(f"[recompose] D5 rebuild(Pro) {d5stat}", flush=True)
    s0v = [v.get("pass_rate") for v in s0_cache_val.values() if isinstance(v.get("pass_rate"), (int, float)) and v["pass_rate"] >= 0]
    print(f"[recompose] s0={len(s0)} chars, val_items={len(val_items)}, cache={len(s0_cache_val)}, "
          f"S0 valid pass={sum(s0v):.0f}/{len(s0v)} (= n_valid {len(s0v)}) walls={ENV_WALLS}", flush=True)
    best_S, best_net = None, {"net": 0, "rescue": 0, "regression": 0, "n_valid": 0}
    for t in [int(x) for x in a.iters.split(",") if x.strip()]:
        pool = open(os.path.join(SRC_RUN, f"experience_iter{t}.md"), encoding="utf-8").read()
        S_orig = open(os.path.join(SRC_RUN, f"skill_iter{t}.md"), encoding="utf-8").read()
        od = os.path.join(REC, f"iter{t}")
        os.makedirs(od, exist_ok=True)
        if os.environ.get("RECOMPOSE_MODE", "recompose") == "frozen":
            # 裁决 12-09: 优先原始冻结候选 (skill_iter{t}.md 原样), 不动其文本
            S_new = S_orig
            print(f"[recompose] iter{t}: FROZEN 原始候选={len(S_new)} chars (compose 跳过)", flush=True)
        elif os.environ.get("RECOMPOSE_MODE") == "frozen_routed":
            # 裁决 12-09 第2条: 真实 eval_on_routed 路由 — 候选仅跑 S₀-fail 题, S₀-pass 题复用 S₀ (绝不打候选)。
            # 候选文本 = 原始冻结候选 (skill_iter{t}.md), 与 frozen 同一候选, 仅路由不同。
            S_new = S_orig
            print(f"[recompose] iter{t}: FROZEN-ROUTED 原始候选={len(S_new)} chars (compose 跳过)", flush=True)
        else:
            S_new = E.compose_global_skill(s0, pool, v2=False, current_skill=None)
            print(f"[recompose] iter{t}: pool={len(pool)} chars → recomposed={len(S_new)} (原落盘={len(S_orig)})", flush=True)
        open(os.path.join(od, f"skill_iter{t}.md"), "w", encoding="utf-8").write(S_new)
        if os.environ.get("RECOMPOSE_MODE") == "frozen_routed":
            # 真实路由: eval_on_routed 返回 4-tuple; 对 S₀-pass 题复用缓存 → 回归结构性不可见。
            mp, md, nr, routed = E.eval_on_routed(val_items, S_new, s0_cache_val, stage="tf_val")
            pi = []
            for r in routed:
                sid = str(r["id"]); s0r = s0_cache_val[sid]
                s0_st = E._state(s0r.get("pass_rate")); c_st = E._state(r.get("pass_rate"))
                pi.append({"id": sid, "s0_status": s0_st, "cand_status": c_st,
                           "s0_pass_rate": s0r.get("pass_rate"), "cand_pass_rate": r.get("pass_rate"),
                           "cand_agent_ok": bool(r.get("agent_ok")), "routed_reused_s0_pass": int(s0_st == 1),
                           "event": ("rescue" if s0_st == 0 and c_st == 1 else
                                     "both_fail" if s0_st == 0 else "neither")})
            s = {"mean_pass": mp, "mean_delta_routed": md, "n_routed": nr,
                 "rescue_routed": sum(1 for x in pi if x["event"] == "rescue"),
                 "n_s0fail": sum(1 for x in pi if x["s0_status"] == 0),
                 "t": t, "s_new_chars": len(S_new), "orig_chars": len(S_orig)}
            with open(os.path.join(od, f"net_val_iter{t}.jsonl"), "w", encoding="utf-8") as f:
                for r in pi:
                    r = dict(r); r["cand_origin"] = "frozen_routed"
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            json.dump(s, open(os.path.join(od, f"iter{t}_state.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            json.dump({"tool": "xmodel_pro_recovery_recompose", "protocol": "eval_on_routed (S₀-pass 复用, 回归不可见)",
                       "cache": work_cache, "cache_src": S0_PRO, "walls": ENV_WALLS},
                      open(os.path.join(od, "recompose_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"[recompose] iter{t}: ROUTED mean_pass={mp:.4f} delta={md:+.4f} n={nr} "
                  f"rescue={s['rescue_routed']} s0fail={s['n_s0fail']}", flush=True)
            continue
        net = E.eval_net(val_items, S_new, s0_cache_val, stage="tf_val", cand_results=None)
        pi = net["per_item"]
        with open(os.path.join(od, f"net_val_iter{t}.jsonl"), "w", encoding="utf-8") as f:
            for r in pi:
                r = dict(r); r["cand_origin"] = os.environ.get("RECOMPOSE_MODE", "recompose")
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = {k: v for k, v in net.items() if not isinstance(v, (list, dict))}
        s.update({"t": t, "s_new_chars": len(S_new), "orig_chars": len(S_orig)})
        json.dump(s, open(os.path.join(od, f"iter{t}_state.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump({"tool": "xmodel_pro_recovery_recompose", "protocol": "engine eval_net, cand_results=None (system role)",
                   "cache": work_cache, "cache_src": S0_PRO, "walls": ENV_WALLS,
                   "compose": "v1 compose_global_skill(s0, experience_iter{t}) 现场重合成"},
                  open(os.path.join(od, "recompose_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[recompose] iter{t}: net={s['net']:+d} rescue={s['rescue']} regress={s['regression']} "
              f"valid={s['n_valid']} cand_infra={s['cand_infra']} net_matched={s['net_matched']:+d} "
              f"cand_pass={s['cand_pass']}/{s['cand_total']}", flush=True)


if __name__ == "__main__":
    main()
