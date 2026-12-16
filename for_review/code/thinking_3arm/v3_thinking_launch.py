#!/usr/bin/env python3
"""Thinking 三臂统一启动器 (S₀ / Evolver / SkillOpt), 2026-12-15.

同一目标 Solver 配置、同一协议, 三臂只差算法:
  env (完全相同):  TARGET/OPTIMIZER_BACKEND=qwen_chat, 同一 model/route/key,
     TARGET_QWEN_CHAT_ENABLE_THINKING=true, TARGET_QWEN_CHAT_THINKING_FIELD=auto,
     TARGET_QWEN_CHAT_REASONING_EFFORT=high, TARGET_QWEN_CHAT_MAX_TOKENS=32768,
     TARGET_QWEN_CHAT_TEMPERATURE=0.7 (协议原值), QWEN_CHAT_STREAM_ON_LONG=1。
  Optimizer 仅改: 力度 (默认 medium) 与预算 (默认 32768), 记入 manifest。
  每臂: install_rpd_guard (进程内 RPM) + install_recorder (全部 solver 请求落盘完整 reasoning)
        + v3_rpd_coordinator.Quota (跨进程 RPD, 若设)。

用法:
  python scripts/v3_thinking_launch.py --arm s0      --out outputs/overnight_thinking_20261215/s0
  python scripts/v3_thinking_launch.py --arm evolver --out .../evolver --iters 1 --train_n 12 --eval_k 1 --n_parallel 3
  python scripts/v3_thinking_launch.py --arm skillopt --out .../skillopt --epochs 1 [...]
"""
import argparse
import json
import os
import sys
import time

ROOT = "/data/zhuldz/lunwen"
SKILLOPT = "/data/zhuldz/skillopt"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
YAML = os.path.join(ROOT, "configs/models_aimp.local.yaml")
S0_LIVEMATH = os.path.join(SKILLOPT, "skillopt/envs/livemathematicianbench/skills/initial.md")
SPLIT = os.path.join(SKILLOPT, "outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42")
SPLIT_V3 = os.path.join(SPLIT, "_v3_thinking")  # train=原18, val=原53 (=probe 71)
GATE6 = "202602:41,202512:25,202602:10,202602:16,202512:16,202602:6"


def apply_common_env(model, target_effort, target_max, opt_effort, opt_max, rpm, tag, arm=""):
    import yaml
    prov = yaml.safe_load(open(YAML, encoding="utf-8"))["providers"][model]
    os.environ.update({
        "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
        "QWEN_CHAT_API_KEY": prov["api_key"],
        "QWEN_CHAT_BASE_URL": prov["base_url"].rstrip("/"),
        "QWEN_CHAT_MODEL": prov.get("model", model),
        "TARGET_DEPLOYMENT": prov.get("model", model), "OPTIMIZER_DEPLOYMENT": prov.get("model", model),
        "QWEN_CHAT_AIGC_USER": prov.get("aigc_user", "zhuldz"),
        "QWEN_CHAT_TEMPERATURE": "0.7",
        "QWEN_CHAT_TIMEOUT_SECONDS": "1800",
        "QWEN_CHAT_STREAM_ON_LONG": "1",
        # solver (target)
        "TARGET_QWEN_CHAT_ENABLE_THINKING": "true",
        "TARGET_QWEN_CHAT_THINKING_FIELD": "auto",
        "TARGET_QWEN_CHAT_REASONING_EFFORT": target_effort,
        "TARGET_QWEN_CHAT_MAX_TOKENS": str(target_max),
        # SkillOpt/skillopt trainer 读 env.max_completion_tokens (其 WORKERS 注入在调用时发生); 此处保持 16384 以与 SkillOpt 臂口径一致。
        "V3_ARM": arm,
        # optimizer
        "OPTIMIZER_QWEN_CHAT_ENABLE_THINKING": "true" if opt_effort else "false",
        "OPTIMIZER_QWEN_CHAT_THINKING_FIELD": "auto",
        "OPTIMIZER_QWEN_CHAT_REASONING_EFFORT": opt_effort or "high",
        "OPTIMIZER_QWEN_CHAT_MAX_TOKENS": str(opt_max),
        "QWEN_CHAT_MAX_RPM": str(rpm), "QWEN_CHAT_BURST": "1",
        "V3_TAG": tag,
        "TF_RUN_ONE_TIMEOUT": os.environ.get("V3_REQUEST_TIMEOUT", "900"),
    })
    import socket as _socket
    if not getattr(_socket, "_v3_default_timeout", False):
        _socket.setdefaulttimeout(float(os.environ["TF_RUN_ONE_TIMEOUT"]))  # C 层 read 超时 (SSL socket 也生效)
        # 关键 (2026-12-15): SSL 层一旦有 read 超时会抛 SSLError 破坏该连接 (http.client 读 chunked body 时必须
        # 无超时); 故 backend 的 recv 路径捕 SSLError 后整请求重试, 见 qwen_backend 注释。这里把 C 层超时
        # 只作为最后防线, 实际依赖 urlopen(timeout) 在 CONNECT/first-byte 阶段生效。
        _socket._v3_default_timeout = True
    for p in (SKILLOPT, SE, "/data/zhuldz/lunwen/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)


def install_hooks(out_dir, rpm, commit_optimizer, tag, rpd):
    from skillopt.model import qwen_backend as qb
    import v3_thinking_common as vc
    if rpd:
        from v3_rpd_coordinator import Quota
        q = Quota(os.environ.get("V3_RPD_STATE", "/tmp/v3_rpd.json"), rpd)
        orig = qb._post_chat_completion

        def _post(payload, timeout, config):
            q.take()
            return orig(payload, timeout, config)
        qb._post_chat_completion = _post
    vc.install_rpd_guard(qb, 60.0 / rpm if rpm else 0)
    state = vc.install_recorder(qb, log_path=os.path.join(out_dir, "requests.jsonl"),
                                commit_optimizer=commit_optimizer, tag=tag)
    return state


def write_manifest(out_dir, args):
    os.makedirs(out_dir, exist_ok=True)
    keys = [k for k in os.environ if k.startswith(("TARGET_QWEN", "OPTIMIZER_QWEN", "QWEN_CHAT_")) and "KEY" not in k]
    man = {"arm": args.arm, "model": args.model, "env": {k: os.environ.get(k) for k in sorted(keys)},
           "argv": sys.argv[1:], "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git": os.popen(f"cd {ROOT} && git rev-parse --short HEAD").read().strip(),
           "skillopt_git": os.popen(f"cd {SKILLOPT} && git rev-parse --short HEAD 2>/dev/null").read().strip(),
           "s0_path": args.s0, "s0_sha": __import__("hashlib").sha256(open(args.s0, encoding="utf-8").read().strip().encode()).hexdigest()[:10],
           "split": SPLIT, "gate6": GATE6}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man




def install_run_one_stage(out_dir, commit_optimizer):
    """包装 run_one: 用 stage_scope 标记当前 solver 调用属于哪个评测阶段 (base/paired/candidate)。"""
    try:
        import tf_global_v2_math as m
        import v3_thinking_common as vc
    except Exception:  # noqa: BLE001
        return
    orig = m.run_one

    def _run_one(item, skill_content, stage="tf_v2_b", k=1, *, retries=2, capture_cb=None):
        with vc.stage_scope(f"{stage}:{str(item.get('id'))}"):
            return orig(item, skill_content, stage=stage, k=k, retries=retries, capture_cb=capture_cb)

    m.run_one = _run_one
    try:
        sef = __import__("skill_evolver_math_f")
        if hasattr(sef, "run_one"):
            sef.run_one = _run_one
    except Exception:  # noqa: BLE001
        pass


def install_session_text_capture(out_dir, commit_optimizer):
    """在 backend 层旁路捕获 (system,user) 文本与逐消息 serial, 供回放评估重建 (skill 文本)。

    包装 _chat_messages_impl (所有对话式接口都经过它)。solver 全量; optimizer 按概率。
    输出 sessions.jsonl: {role, serial, system, user}; LM 消息列表序列化为 {"_parts":[...]}。
    """
    import json as _json
    from skillopt.model import qwen_backend as qb
    from skillopt.model import common as _common  # noqa: F401  (确保已加载)
    import threading as _thr
    import random as _rnd
    path = os.path.join(out_dir, "sessions.jsonl")
    fh = open(path, "a", encoding="utf-8", buffering=1)
    lock = _thr.Lock()
    counters = {"solver": 0, "optimizer": 0}
    orig = qb._chat_messages_impl

    def _ser(messages):
        # LM 消息对象可能是 dict, 或带 content/role/tool_calls 的对象; 统一为可回放 dict (内容层面)
        out = []
        for msg in messages or []:
            if isinstance(msg, dict):
                out.append({k: (v if isinstance(v, (str, int, float, bool, type(None), dict, list)) else str(v)) for k, v in msg.items()})
            else:
                d = {"role": getattr(msg, "role", "user"), "content": getattr(msg, "content", "") or ""}
                for k in ("tool_calls", "tool_call_id", "name"):
                    v = getattr(msg, k, None)
                    if v:
                        d[k] = v
                out.append(d)
        return out

    def _impl(messages, max_completion_tokens, retries, stage, *, role, **kw):
        keep = role == "target" or commit_optimizer is None or _rnd.random() < commit_optimizer
        if keep:
            try:
                ser = _ser(messages)
                system = next((x.get("content") for x in ser if x.get("role") == "system"), "")
                user = next((x.get("content") for x in reversed(ser) if x.get("role") != "system"), "")
                with lock:
                    ser_no = counters[role]
                    counters[role] += 1
                    fh.write(_json.dumps({"role": "solver" if role == "target" else "optimizer",
                                          "serial": ser_no, "stage": stage,
                                          "system": system, "user": user}, ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001
                pass
        return orig(messages, max_completion_tokens, retries, stage, role=role, **kw)

    qb._chat_messages_impl = _impl


def run_s0_via_backend(a, out_dir):
    """S₀ 臂: 经 backend (chat_target_message) 调用, 使 requests.jsonl 与其它臂同构可回查。"""
    import json as _json
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import tf_global_v2_math as m
    from skillopt.model import qwen_backend as qb
    s0 = open(a.s0, encoding="utf-8").read()
    _all = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
    _all.update({str(i["id"]): i for i in m.load_split(SPLIT, "train", shuffle_seed=0)})
    val = _all
    ids = [x for x in (a.ids.split(",") if a.ids else GATE6.split(",")) if x]
    missing = [x for x in ids if x not in val]
    if missing:
        raise SystemExit(f"ids not in val: {missing}")
    res_path = os.path.join(out_dir, "s0_results.jsonl")
    fh = open(res_path, "a", encoding="utf-8")
    lock = threading.Lock()
    _done = set()
    try:
        for _l in open(res_path, encoding="utf-8"):
            _r = _json.loads(_l)
            if "err" not in _r:
                _done.add(_r["qid"])
        print(f"[s0] resume: {len(_done)} items already done", flush=True)
    except FileNotFoundError:
        pass

    def one(iid, k):
        it = val[iid]
        system = m._build_system(s0)
        user = m._build_user(it)
        rec = {"qid": iid, "k": k, "gold": it["correct_choice"]["label"]}
        t = time.time()
        try:
            msg, usg = qb.chat_target_message(system=system, user=user, max_completion_tokens=a.target_max,
                                              retries=3, stage="v3_s0", timeout=1800)
            ch = (dict(getattr(msg, "metadata", {}) or {}).get("choice0") or {})
            msgd = ch.get("message") or {}
            reason = msgd.get("reasoning_content") or ""
            ev = m.math_evaluate(msg.content or "", it["correct_choice"], it["choices"])
            rec.update({"finish": ch.get("finish_reason"), "ct": (usg or {}).get("completion_tokens"),
                        "reason_chars": len(reason), "content": msg.content or "", "reason": reason,
                        "em": ev.get("em"), "pred": ev.get("predicted_label"), "elapsed": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            rec.update({"err": f"{type(e).__name__}: {str(e)[:300]}", "elapsed": round(time.time() - t, 1)})
        with lock:
            fh.write(_json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(_json.dumps({x: rec.get(x) for x in ("qid", "finish", "ct", "reason_chars", "em", "elapsed", "err")}, ensure_ascii=False), flush=True)

    jobs = [(i, k) for i in ids for k in range(a.k) if i not in _done]
    from concurrent.futures import wait as _wait
    ex = ThreadPoolExecutor(max_workers=1)
    futs = [ex.submit(one, *j) for j in jobs]
    done, not_done = _wait(futs, timeout=3600 * len(jobs) + 600)
    for f in not_done:
        with lock:
            fh.write(_json.dumps({"qid": "?", "err": "global deadline (thread hung)"}) + "\n")
    print(f"[s0] done={len(done)} hung={len(not_done)}", flush=True)
    ex.shutdown(wait=False)


def run_evolver_with_bounded_requests(a, out_dir):
    """Evolver = 现有正式算法 F.main (不改算法)。只打开推理证据采集 (记录层已启用):
    TF_CAPTURE_REASONING=1 让 run_one 走 return_message 路径并把 reasoning 写入结果 (供诊断/落盘)。"""
    os.environ["TF_CAPTURE_REASONING"] = "1"
    install_run_one_stage(out_dir, a.commit_optimizer)
    sys.argv = ["run_f.py", "--fresh", "--v2-full", "--iters", str(a.iters),
                "--n_parallel", str(a.n_parallel), "--eval_k", str(a.eval_k), "--train_n", str(a.train_n),
                "--tree-root", os.path.join(out_dir, "tree"), "--out_dir", out_dir,
                "--branch-id", "v3_think", "--s0", a.s0]
    if a.probe_ids:
        sys.argv += ["--probe_ids", a.probe_ids]
    import run_f
    run_f.main()


def run_glm_s0(a, out_dir):
    """GLM NB S₀ baseline (全 select71), 经 backend (chat_target) + 记录层, 与其余臂同格式。"""
    import json as _json
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import yaml
    prov = yaml.safe_load(open(YAML, encoding="utf-8"))["providers"]["glm-5.2"]
    os.environ.update({"QWEN_CHAT_API_KEY": prov["api_key"], "QWEN_CHAT_BASE_URL": prov["base_url"].rstrip("/"),
                       "QWEN_CHAT_MODEL": "glm-5.2", "QWEN_CHAT_MAX_TOKENS": str(a.target_max),
                       "QWEN_CHAT_TEMPERATURE": "0.0", "QWEN_CHAT_TIMEOUT_SECONDS": "900",
                       "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat", "TF_EVAL_WORKERS": str(a.rpm)})
    for _p in (SKILLOPT, SE, os.path.join(SE, "runf_lib"), "/data/zhuldz/lunwen/scripts"):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import tf_global_v2_math as m
    from skillopt.model import qwen_backend as qb
    import qwen_stream_patch
    qwen_stream_patch.install(qb, enabled=True)
    import glm_thinking_off_patch
    glm_thinking_off_patch.install(qb, enable_thinking=False)
    qb.TARGET_CONFIG.enable_thinking = False
    qb.TARGET_CONFIG.temperature = 0.0
    qb.TARGET_CONFIG.max_tokens = int(a.target_max)
    s0 = open(a.s0, encoding="utf-8").read()
    val = m.load_split(SPLIT, "val", shuffle_seed=0)
    tr = m.load_split(SPLIT, "train", shuffle_seed=0)[:12]
    items = tr + val
    if a.ids:
        keep = set(a.ids.split(","))
        items = [it for it in items if str(it["id"]) in keep]
    res_path = os.path.join(out_dir, "s0_results.jsonl")
    fh = open(res_path, "a", encoding="utf-8")
    lock = threading.Lock()

    from concurrent.futures import wait as _wait

    def one(it):
        t = time.time()
        rec = {"qid": str(it["id"]), "gold": it["correct_choice"]["label"]}
        try:
            out, usg = qb.chat_target(system=m._build_system(s0), user=m._build_user(it),
                                      max_completion_tokens=int(a.target_max), retries=3, stage="glm_s0", timeout=900)
            ev = m.math_evaluate(out or "", it["correct_choice"], it["choices"])
            rec.update({"content": out, "em": ev.get("em"), "pred": ev.get("predicted_label"),
                        "ct": (usg or {}).get("completion_tokens"), "elapsed": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            rec.update({"err": f"{type(e).__name__}: {str(e)[:200]}"})
        with lock:
            fh.write(_json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
    ex = ThreadPoolExecutor(max_workers=max(1, a.rpm // 4))
    futs = {ex.submit(one, it): it for it in items}
    done, not_done = _wait(list(futs), timeout=900 * max(1, len(items) // max(1, a.rpm // 4)) + 600)
    n_lost = 0
    for f in not_done:
        n_lost += 1
        it = futs[f]
        with lock:
            fh.write(_json.dumps({"qid": str(it["id"]), "gold": it["correct_choice"]["label"],
                                  "err": "global deadline (thread hung)"}, ensure_ascii=False) + "\n")
    print(f"[glm_s0] finished: done={len(done)} lost_to_hang={n_lost}", flush=True)
    ex.shutdown(wait=False)


def skillopt_train_args(a, out_dir):
    # train.py resolves CLI/YAML and then sets each deployment, overriding the initial env.
    model = os.environ["QWEN_CHAT_MODEL"]
    route = os.environ["QWEN_CHAT_BASE_URL"]
    s0 = os.path.abspath(a.s0)
    if not os.path.isfile(s0):
        raise FileNotFoundError(s0)
    return ["--config", os.path.join(SKILLOPT, "configs/livemathematicianbench/default.yaml"),
            "--num_epochs", str(a.epochs), "--train_size", str(a.train_size), "--batch_size", str(a.batch_size),
            "--split_dir", SPLIT_V3, "--sel_env_num", str(a.sel_env_num),
            "--use_theorem", os.environ.get("V3_USE_THEOREM", "false"), "--use_sketch", "false",
            "--shuffle_choices", os.environ.get("V3_SKILLOPT_SHUFFLE", "true"),
            "--cfg-options", f"env.max_completion_tokens={a.target_max}",
            "--max_steps", str(os.environ.get("V3_SKILLOPT_MAX_STEPS", "20")),
            "--out_root", out_dir, "--workers", "6", "--max_api_workers", "4",
            "--backend", "qwen_chat", "--target_backend", "qwen_chat", "--optimizer_backend", "qwen_chat",
            "--target_model", model, "--optimizer_model", model,
            "--target_qwen_chat_base_url", route, "--optimizer_qwen_chat_base_url", route,
            "--target_qwen_chat_max_tokens", str(a.target_max),
            "--optimizer_qwen_chat_max_tokens", str(a.opt_max), "--skill_init", s0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["s0", "evolver", "skillopt"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-v3.2")
    ap.add_argument("--backend", default="", choices=["", "glm"], help="glm: GLM Thinking 专用路径 (stream+thinking-off patch)")
    ap.add_argument("--s0", default=S0_LIVEMATH)
    ap.add_argument("--target-effort", default="high")
    ap.add_argument("--target-max", type=int, default=32768)
    ap.add_argument("--opt-effort", default="medium")
    ap.add_argument("--opt-max", type=int, default=32768)
    ap.add_argument("--rpm", type=int, default=20)
    ap.add_argument("--rpd", type=int, default=0, help="跨进程共享日配额 (0=不限)")
    ap.add_argument("--commit-optimizer", type=float, default=1.0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--train_n", type=int, default=12)
    ap.add_argument("--eval_k", type=int, default=1)
    ap.add_argument("--n_parallel", type=int, default=3)
    ap.add_argument("--probe_ids", default="")
    ap.add_argument("--v2_full", action="store_true", default=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train_size", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--sel_env_num", type=int, default=71)
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    if a.backend == "glm" or a.model == "glm-5.2":
        if a.arm == "s0":
            run_glm_s0(a, out_dir)
        else:
            run_glm_evolver(a, out_dir)
        return
    apply_common_env(a.model, a.target_effort, a.target_max, a.opt_effort, a.opt_max, a.rpm, a.arm, a.arm)
    state = install_hooks(out_dir, a.rpm, a.commit_optimizer, a.arm, a.rpd)
    install_session_text_capture(out_dir, a.commit_optimizer)
    man = write_manifest(out_dir, a)
    print(f"[manifest] arm={a.arm} out={out_dir} env_target_effort={a.target_effort} target_max={a.target_max}", flush=True)

    arm = a.arm
    if arm == "s0":
        run_s0_via_backend(a, out_dir)
    elif arm == "evolver":
        run_evolver_with_bounded_requests(a, out_dir)
    else:
        for role in ("target", "optimizer"):
            # The external adapter's per-request Thinking helper reads lowercase role prefixes.
            for suffix in ("THINKING_FIELD", "REASONING_EFFORT"):
                os.environ[f"{role}_QWEN_CHAT_{suffix}"] = os.environ[f"{role.upper()}_QWEN_CHAT_{suffix}"]
        sys.argv = [os.path.join(SKILLOPT, "scripts/train.py"), *skillopt_train_args(a, out_dir)]
        import runpy
        runpy.run_path(os.path.join(SKILLOPT, "scripts/train.py"), run_name="__main__")

    import v3_thinking_common as vc
    summ = vc.write_summary(state, {"arm": arm, "out": out_dir})
    print("[summary]", json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


# ---- GLM Thinking 专用 (EVOLVER) ----
def run_glm_evolver(a, out_dir):
    import runpy
    import yaml
    prov = yaml.safe_load(open(YAML, encoding="utf-8"))["providers"]["glm-5.2"]
    os.environ.update({
        "QWEN_CHAT_API_KEY": prov["api_key"], "QWEN_CHAT_BASE_URL": prov["base_url"].rstrip("/"),
        "QWEN_CHAT_MODEL": "glm-5.2", "QWEN_CHAT_MAX_TOKENS": str(a.target_max),
        "QWEN_CHAT_TEMPERATURE": "0.0", "QWEN_CHAT_ENABLE_THINKING": "false",
        "QWEN_CHAT_MAX_RPM": str(a.rpm), "QWEN_CHAT_BURST": "1",
        "QWEN_CHAT_TIMEOUT_SECONDS": "900", "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
        "TF_EVAL_WORKERS": str(a.rpm)})
    sys.path.insert(0, SKILLOPT); sys.path.insert(0, "/data/zhuldz/lunwen/scripts"); sys.path.insert(0, SE)
    sys.path.insert(0, os.path.join(SE, "runf_lib"))
    from skillopt.model import qwen_backend
    import qwen_stream_patch
    qwen_stream_patch.install(qwen_backend, enabled=True)
    import glm_thinking_off_patch
    glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
    if not getattr(qwen_backend, "_glm_stream_forced", False):
        _orig = qwen_backend._post_chat_completion
        def _force(payload, timeout, config):
            if isinstance(payload, dict) and payload.get("stream") is not True:
                payload = dict(payload, stream=True)
            return _orig(payload, timeout, config)
        qwen_backend._post_chat_completion = _force
        qwen_backend._glm_stream_forced = True
    sys.argv = ["run_f.py", "--fresh", "--v2-full", "--iters", str(a.iters), "--n_parallel", str(a.n_parallel),
                "--eval_k", str(a.eval_k), "--train_n", str(a.train_n), "--tree-root", os.path.join(out_dir, "tree"),
                "--out_dir", out_dir, "--branch-id", "v3_glm", "--s0", a.s0]
    if a.probe_ids:
        sys.argv += ["--probe_ids", a.probe_ids]
    runpy.run_path(os.path.join(SE, "run_f.py"), run_name="__main__")
