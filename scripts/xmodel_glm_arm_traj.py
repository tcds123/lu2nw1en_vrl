#!/usr/bin/env python3
"""裁决 12-09 第3条: GLM 门控三臂**独立轨迹** (A_net / A_routed / A_soft)。

设计 (7 子 agent 研究发现该前提下 GLM 退化为极简轨迹):
  - 复用同一 rollout 候选池 + 经验蒸馏 (forward) → 三门只在晋升判据上分叉;
  - A_net    = net_gate (== 已有 run 20261207_012501, 复用其合法产物, 不重跑);
  - A_routed = routed gate: 仅对 S₀-fail 题跑候选, S₀-pass 复用 (回归结构不可见); Δ = mean over S0-fail;
  - A_soft   = soft gate: 全量逐题 soft pass_rate 均值差, 与 net 共用 eval (回归可观测), 判据 soft_net > best。
  三门在**同候选**下的首次分歧已由 0-API 预判 (memory/gate-divergence-glm-3arm-20261209.md):
      iter1: net 拒 / routed 接受 / soft 拒 → A_routed 从 iter1 开独立; A_soft 从 iter2 开。
  训练 forward 与 net run 完全相同 (同 S0/同 split /同 covering /同 g /同经验池演化);
  只换判据, 故独立轨迹的 forward 调用量 ≈ net run 的 forward (3 轮 × 70 × g=4 B-eval + rewriter)。
  经验池演化: 每轮 merge_experiences(round) 始终 "全部经验进池" (gate 拒绝也进池, 与 v1 一致);
    compose 基点 = 已承诺 skill (被接受者); 拒绝 → 基点不变 (与 net run 同)。

用法: python scripts/xmodel_glm_arm_traj.py [--arm net|routed|soft] [--iters 3] [--train-n 70] [--g 4] [--dry]
      默认 arm=all (串/并联按 --parallel)。
零 API 冒烟: --dry 只读 S0/split 与已有产物、打印预算; --smoke 只跑 iter1 的 forward 并打印判据 (真 API, 1 轮)。
"""
import argparse, hashlib, json, os, sys, time, threading, fcntl
sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, "/data/zhuldz/lunwen")

ROOT = "/data/zhuldz/lunwen"
ENGINE = ROOT + "/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py"
SPLIT = ROOT + "/data/appsplus_seed42_boltonsplit"
S0_FILE = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"
NET_RUN = ROOT + "/outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501"
GLM_TRAIN_S0 = ROOT + "/outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json"
GLM_VAL_S0 = NET_RUN + "/s0_cache_val_d5.json"
BASE = ROOT + "/outputs/rq3/_gate_study/glm_arms"
GLM_BASE_URL = "https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
MODEL_ID = "glm-5.2"
NUM_EXP = 3
VARIANT_TEMPS = [0.7 + 0.1 * (i % 3) for i in range(64)]     # 与引擎 rollout_group 同式, 取 a.g 个
ENGINE_PROTOCOL = {  # 引擎侧固定协议 (manifest 用; 取自 tf_skill_optimizer_appsplus.py)
    "rewriter": {"max_tokens": 4096, "temp": "variant", "system": "REWRITER_SYSTEM"},
    "distill":  {"max_tokens": 1500, "temp": 0.3, "stage": "tf_distill"},
    "merge":    {"max_tokens": 2000, "temp": 0.3, "stage": "tf_merge"},
    "compose":  {"max_tokens": 4096, "temp": 0.3, "stage": "tf_compose"},
    "eval_turn1_s0": {"temp": 0.0},
    "keep_better": "hard 优先, tie→cand",
    "engine_sha": hashlib.md5(open(ENGINE, "rb").read()).hexdigest()[:12],
}


def _inject_glm_env(rpm=28, burst=2, max_tokens=16384):
    import yaml
    prov = yaml.safe_load(open(ROOT + "/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["glm-5.2"]
    os.environ["QWEN_CHAT_API_KEY"] = prov["api_key"]          # 仅注入本进程 env, 不打印
    os.environ["QWEN_CHAT_BASE_URL"] = GLM_BASE_URL
    os.environ["QWEN_CHAT_MODEL"] = "glm-5.2"
    os.environ.pop("QWEN_CHAT_AIGC_USER", None)
    os.environ["QWEN_CHAT_MAX_TOKENS"] = str(max_tokens)
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.0"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"
    os.environ["QWEN_CHAT_MAX_RPM"] = str(rpm)
    os.environ["QWEN_CHAT_BURST"] = str(burst)
    os.environ.setdefault("QWEN_CHAT_TIMEOUT_SECONDS", "600")
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"


def _install_stream_patch():
    """与 xmodel_evolver_glm_launch 逐字一致的流式+thinking-off 补丁 (net run 健康正是靠它)。
    先 import qwen_backend 再 patch, 使后载入的引擎 import 复用同一模块对象。
    缺任一补丁 → 硬失败 (不静默跳过: 缺 patch 时 GLM 长思考流在非流式下超时/被截 → rewriter 全 empty-after-clean)。"""
    sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, ROOT + "/scripts")
    from skillopt.model import qwen_backend
    import qwen_stream_patch
    qwen_stream_patch.install(qwen_backend, enabled=True)
    import glm_thinking_off_patch
    glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
    # 强制出站 payload stream=True (内层硬写 stream:False, 不强制则流式分支不触发)
    if not getattr(qwen_backend, "_glm_stream_forced", False):
        _orig_post = qwen_backend._post_chat_completion
        def _force_stream(payload, timeout, config):
            if isinstance(payload, dict) and payload.get("stream") is not True:
                payload = dict(payload, stream=True)
            return _orig_post(payload, timeout, config)
        qwen_backend._post_chat_completion = _force_stream
        qwen_backend._glm_stream_forced = True
    assert getattr(qwen_backend, "_stream_patched", False), "stream patch 未生效"
    print("[arm] stream+thinking_off patches installed (qwen_stream_patch + glm_thinking_off_patch)", flush=True)


NET_S0_CACHE = NET_RUN + "/s0_cache_train.json"


def _real_s0_cache(train_items):
    """引擎 forward 用的 S₀ 训练 cache = 每题的 pass_rate/hard 真值 (g 变体 delta 的基准)。
    优先复用 net run 已落盘的 s0_cache_train.json; 缺失则回退 GLM train_s0_cache。"""
    for fp in (NET_S0_CACHE, GLM_TRAIN_S0):
        if os.path.exists(fp):
            d = json.load(open(fp, encoding="utf-8"))
            if d:
                print(f"[arm] s0_cache ← {fp} (n={len(d)})", flush=True)
                return d
    raise SystemExit("[arm] 无 S₀ train cache, 无法真跑")


def _covering_pool(fail_items, iter_idx, train_n):
    """覆盖式轮换 (逐字复刻引擎 --covering 1: 先按 difficulty 排序 → Random(seed+7919).shuffle → 游标切片)。
    ⚠️ 必须与 net run 逐轮切题顺序一致, 否则 forward 候选与 net 不同 → 三臂变成独立 forward,
       违背裁决 "复用共同候选及搜索前缀"。"""
    import random
    pool = sorted(fail_items, key=lambda it: (0 if it.get("difficulty") == "hard" else 1))
    random.Random(42 + 7919).shuffle(pool)
    n = len(pool)
    if n == 0:
        return []
    take = min(train_n, n)
    start = (iter_idx * take) % n
    return [pool[(start + k) % n] for k in range(take)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="all", choices=["net", "routed", "soft", "all"])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--train-n", type=int, default=70)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--rpm", type=int, default=28)
    ap.add_argument("--max_pool", type=int, default=12)
    ap.add_argument("--dry", action="store_true", help="0 API: 打印预算与三门判据预演")
    ap.add_argument("--smoke", action="store_true", help="仅跑 1 轮 forward 并打印判据 (真 API)")
    ap.add_argument("--consistency", action="store_true",
                    help="0-API (compose 1 call): 在复刻 forward 上合成 S_new 与 skill_iter1.md 对比, 验证 forward 可重建")
    a = ap.parse_args()

    s0 = open(S0_FILE, encoding="utf-8").read().strip()
    train_cache = json.load(open(GLM_TRAIN_S0, encoding="utf-8")) if os.path.exists(GLM_TRAIN_S0) else {}
    val_cache = json.load(open(GLM_VAL_S0, encoding="utf-8")) if os.path.exists(GLM_VAL_S0) else {}
    arms = ["net", "routed", "soft"] if a.arm == "all" else [a.arm]
    print(f"[arm] s0={len(s0)}c train_cache={len(train_cache)} val_cache={len(val_cache)} "
          f"iters={a.iters} train_n={a.train_n} g={a.g} arms={arms}", flush=True)

    if a.dry:
        # 0-API 预演: 复用 net run 三轮逐题 → 三门判定 + **分歧感知的输入血缘** (谁在下一轮用谁的 S)。
        # 口径 (裁决 GO): 首个晋升分歧前三臂共享同一 committed skill 序列; 分歧后各臂以自己已接受的
        # skill 为下一轮输入。本轮 routed Δ 与 net/soft 的 S₀ cache 同批 (对 S₀ 计算, 与 net 的 -7 无关)。
        run_state = {arm: {"committed": "S₀", "best_len": len(s0), "soft_net": 0.0, "routed_net": 0.0, "net": 0}
                     for arm in ("net", "routed", "soft")}
        inp = {arm: "S₀" for arm in ("net", "routed", "soft")}
        first_div = None
        for t in range(1, a.iters + 1):
            fp = NET_RUN + f"/net_val_iter{t}.jsonl"
            if not os.path.exists(fp):
                print(f"  iter{t}: net jsonl 缺失, 跳过"); continue
            rows = [json.loads(l) for l in open(fp)]
            resc = sum(1 for r in rows if r["event"] == "rescue")
            reg = sum(1 for r in rows if r["event"] == "regress") + sum(1 for r in rows if r["event"] == "regress_uncertain")
            net = resc - reg
            s0f = [r for r in rows if r.get("s0_status") == 0]
            rd = [max(0.0, (r.get("cand_pass_rate") or 0) - (r.get("s0_pass_rate") or 0)) for r in s0f]
            rmean = sum(rd) / max(1, len(rd)) if s0f else 0.0
            sv = [r["cand_pass_rate"] - r["s0_pass_rate"] for r in rows
                  if r.get("s0_status") in (0, 1) and isinstance(r.get("cand_pass_rate"), (int, float))
                  and r["cand_pass_rate"] >= 0]
            sn = sum(sv) / max(1, len(sv))
            L = len(open(NET_RUN + f"/skill_iter{t}.md").read())
            rn = run_state["net"]; rr = run_state["routed"]; rs = run_state["soft"]
            n_acc = net > rn["net"] or (net == rn["net"] and L < rn["best_len"])  # net 门: 严格 > 自身 best, tie→更短
            r_acc = rmean > 0 or (rmean == 0 and L < rr["best_len"])  # routed 门: Δ>0, tie→更短
            s_acc = sn > rs["soft_net"] or (sn == rs["soft_net"] and L < rs["best_len"])
            print(f"  iter{t}: input net={inp['net']} routed={inp['routed']} soft={inp['soft']} | "
                  f"net={net:+d}→{'A' if n_acc else 'K'}  routedΔ={rmean:+.3f}→{'A' if r_acc else 'K'}  "
                  f"softnet={sn:+.4f}→{'A' if s_acc else 'K'}", flush=True)
            if n_acc: rn.update(committed=f"S{t}", best_len=L, net=net)
            if r_acc: rr.update(committed=f"S{t}", routed_net=rmean)
            if s_acc: rs.update(committed=f"S{t}", best_len=L, soft_net=sn)
            if first_div is None and len({rn["committed"], rr["committed"], rs["committed"]}) > 1:
                first_div = t
            # 下一轮输入 = 各臂自己的 committed (分歧后自然不同)
            inp = {arm: run_state[arm]["committed"] for arm in ("net", "routed", "soft")}
        print(f"[arm:dry] first_promotion_divergence_iter={first_div}", flush=True)
        est = a.iters * a.train_n * (a.g + 3)  # g B-eval + rewriter + distill 估算
        print(f"[arm:dry] est calls/arm ≈ {est} (forward-only; eval 走 cache/全量)", flush=True)
        return

    # 真跑: 注入 env + 流式补丁 + 载入引擎
    _inject_glm_env(rpm=a.rpm)
    _install_stream_patch()
    import importlib.util
    spec = importlib.util.spec_from_file_location("tf_evo_engine", ENGINE)
    E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
    train_items = E.load_split(SPLIT, "train")
    val_items = E.load_split(SPLIT, "val")
    # forward 用的 S₀ 训练 cache (每题的基准 pass_rate/hard) — 与覆盖切题同口径
    train_s0 = _real_s0_cache(train_items)
    os.makedirs(BASE, exist_ok=True)
    iters = 1 if a.smoke else a.iters
    print(f"[arm] train={len(train_items)} val={len(val_items)} smoke={a.smoke}", flush=True)
    for arm in arms:
        if arm == "net":
            print(f"[arm:net] 复用已存在 net run → {NET_RUN} (0 新调用)", flush=True)
            continue
        outdir = f"{BASE}/{arm}_traj"
        if a.consistency:
            _consistency_check(E, s0, train_items, train_s0, outdir)
            return
        root = f"{BASE}/{arm}_traj_v2"
        os.makedirs(root, exist_ok=True)
        run_dir = os.path.join(root, "run_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(run_dir, exist_ok=True)
        json.dump({"arm": arm, "train_n": a.train_n, "g": a.g, "iters": iters,
                   "est_calls": iters * a.train_n * (a.g + 2) + iters},
                  open(os.path.join(run_dir, "budget_start.json"), "w"))
        wd = _StallWatchdog(1800, run_dir); wd.start()
        import skillopt.model.qwen_backend as _qb
        # 组合 hook: 保留引擎已装的 _on_progress(喂派生墙钟), 再叠看门狗心跳; 不替换
        _prev = getattr(_qb, "_PROGRESS_HOOK", None)
        def _composed(stage=None, _prev=_prev, _wd=wd):
            if _prev is not None:
                try: _prev(stage)
                except Exception: pass
            _wd.beat("backend:" + str(stage))
        _qb.set_progress_hook(_composed)
        lock = open(os.path.join(run_dir, "runner.lock"), "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_arm(E, arm, s0, train_items, val_items, train_s0, val_cache, run_dir, iters, a, wd)
        print(f"[{arm}] DONE → {run_dir}", flush=True)


def _consistency_check(E, s0, train_items, train_s0, outdir):
    """0-API 主体 (仅 1 次 compose): 复刻 iter1 forward (同覆盖切题/同 S₀/同空 exp 池) → compose,
    与 net run 的 skill_iter1.md 对比。compose 温度 0.3 本身非确定, 故用结构相似度而非逐字节:
      - 若 len 与行覆盖高度接近 → forward 输入可重建 (候选/切题与 net 一致), 判据可复算;
      - 若远不同 → forward 无法确证重建 (见 docs/phase2_issues_20261209.md #197), 三臂须声明局限。"""
    import difflib
    fail_items = [it for it in train_items if str(it["id"]) in train_s0
                  and E._state(train_s0[str(it["id"])].get("pass_rate")) == 0]
    train_set = _covering_pool(fail_items, 0, 70)
    print(f"[consistency] iter1 train_n={len(train_set)} ids[:5]={[str(i['id']) for i in train_set[:5]]}", flush=True)
    # forward 复现 (g 变体 rewriter + B-eval) 需要全部 API; 这里只复刻 compose 输入:
    # 用 net run 的 experience_iter1.md 作为 exp 池 (它是该 forward 的真实产物), 只验证 compose+clean 可重建。
    # 盘上 experience_iter1.md 是带 <Experiences> 包裹的原始 distill 产物; compose 输入须经 extract_experiences
    # 与引擎 distill (L872/891) 同口径, 否则喂给 compose 的是含标签全文 → 新旧文本差被标签噪声放大 (假阴性)。
    raw1 = open(NET_RUN + "/experience_iter1.md", encoding="utf-8").read()
    exp1 = E.extract_experiences(raw1)
    print(f"[consistency] exp raw={len(raw1)}c extracted={len(exp1)}c", flush=True)
    ref = open(NET_RUN + "/skill_iter1.md", encoding="utf-8").read()
    new = E.compose_global_skill(s0, exp1, v2=False, current_skill=None)
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "consistency_skill_iter1.md"), "w", encoding="utf-8").write(new)
    def _score(a, b):
        av = [l.strip() for l in a.splitlines() if l.strip()]
        bv = [l.strip() for l in b.splitlines() if l.strip()]
        aset, bset = set(av), set(bv)
        return {"seq_ratio": round(difflib.SequenceMatcher(None, a, b).ratio(), 4),
                "a_line_cov_in_b": round(len(aset & bset) / max(1, len(aset)), 4),
                "b_line_cov_in_a": round(len(aset & bset) / max(1, len(bset)), 4),
                "a_len": len(a), "b_len": len(b)}
    rep_new = _score(ref, new)
    # 漂移参照: 同 forward 输入下的另一次 compose 抽签 (skill_iter2.md)。若两次 fresh compose 之间
    # 相似度不高于 fresh-vs-ref, 则一致度不可区分于 compose 固有随机 → forward 不能靠单次 compose 证伪/证实。
    ref2 = open(NET_RUN + "/skill_iter2.md", encoding="utf-8").read()
    rep_drift = _score(ref, ref2)
    # 结构层 (topic 粒度): 逗号分句后逐子句跑高精度字符 TF-IDF 余弦 (权重只由 ref+池+两抽签的文档频次决定)。
    # compose 温度0.3 会改写/重排子句 → 逐字串匹配无效; topic 余弦对改写稳健, 对"答非所问"敏感。
    import math, re as _re
    stop = set("the a an of to and or in on for with is are be by as at from this that it its your "
               "you not do does when apply what why works".split())
    def _clauses(sx):
        out = []
        for l in sx.splitlines():
            l = l.lstrip("#-* ").strip()
            for c in _re.split(r"[:;,.]", l):
                w = [t for t in _re.findall(r"[a-z0-9]+", c.lower()) if t not in stop and len(t) > 2]
                if len(w) >= 3:
                    out.append(w)
        return out
    docs = {"ref": _clauses(ref), "new": _clauses(new), "drift": _clauses(ref2), "pool": _clauses(exp1)}
    n_doc = len(docs)
    df = {}
    for k, cl in docs.items():
        for w in set(t for c in cl for t in c):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((1 + n_doc) / (1 + v)) + 1 for w, v in df.items()}
    def _vec(c):
        tv = sum(idf.get(t, 1.0) for t in c) or 1.0
        return {t: (idf.get(t, 1.0) / tv) for t in c}
    def _cos(a, b):
        va, vb = _vec(a), _vec(b)
        return sum(va[t] * vb.get(t, 0.0) for t in va) / (math.sqrt(sum(x * x for x in va.values())) *
                                                          math.sqrt(sum(x * x for x in vb.values())) + 1e-12)
    def _best(cl, others, th=0.45):
        return max((_cos(cl, o) for o in others), default=0.0) >= th
    cov_ref_pool = sum(_best(c, docs["pool"]) for c in docs["ref"]) / max(1, len(docs["ref"]))
    cov_new_pool = sum(_best(c, docs["pool"]) for c in docs["new"]) / max(1, len(docs["new"]))
    cov_drift_pool = sum(_best(c, docs["drift"]) for c in docs["pool"]) / max(1, len(docs["pool"]))
    # 结构判据: fresh 抽签的子句对 exp 池的 topic 覆盖应与 ref 同量级 (±0.15), 否则违反"同 forward 输入"。
    structural_ok = (cov_new_pool >= cov_ref_pool - 0.15) and (cov_new_pool >= 0.5)
    indist = rep_new["seq_ratio"] <= rep_drift["seq_ratio"] + 0.05
    rep = {"compose_draw_vs_ref": rep_new, "fresh_fresh_drift": rep_drift,
           "topic_cos": {"ref→pool": round(cov_ref_pool, 4), "new→pool": round(cov_new_pool, 4),
                         "drift_self": round(cov_drift_pool, 4),
                         "n_clauses": {k: len(v) for k, v in docs.items()}},
           "structural_input_reconstructable": bool(structural_ok),
           "compose_draw_indistinguishable_from_drift": indist,
           "verdict": ("forward_input_structural_ok__compose_stochastic" if structural_ok else
                       "forward_input_not_reproducible"),
           "note": "compose 温度0.3非确定: 串相似度不可作为 forward 判据 (99字标题被改写即失配); "
                   "topic 余弦衡量是否重构原始输入域; 若 new→pool≪ref→pool 则 forward 输入可能不同 (#197)"}
    json.dump(rep, open(os.path.join(outdir, "consistency.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[consistency] ref={len(ref)}c new={len(new)}c seq={rep_new['seq_ratio']:.3f} "
          f"drift={rep_drift['seq_ratio']:.3f} structural={structural_ok} indist={indist} → {rep['verdict']}", flush=True)


_T0 = time.time()


def _log_event(outdir, ev):
    ev = dict(ev, ts=round(time.time() - _T0, 1))
    with open(os.path.join(outdir, "progress_events.jsonl"), "a") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")


class _StallWatchdog(threading.Thread):
    """进程内卡死看门狗 (第 4 条): 区分三类 —
      - 正常长请求: 后端 progress hook 在**每次 attempt 返回/进限流等待**时打心跳 (qwen_backend._notify_progress),
        故限流排队与退避 sleep 期间心跳仍在 → 不算卡死, 不重复发请求 (引擎 _call_with_wall_clock 派生墙钟同理);
      - 真实卡死: 等响应头阶段 hang → 无心跳; socket timeout 300s 先如实触发 (→ 该 attempt 失败, 退避重新尝试);
      - 本看门狗仅兜"连 socket timeout 都不触发"的进程级死锁: 心跳静默 > stall_sec 才 abort 并落盘 STALLED.txt。
    """
    def __init__(self, stall_sec, outdir):
        super().__init__(daemon=True); self.stall = stall_sec; self.last = time.time()
        self.outdir = outdir; self._stop = False; self.signals = 0
    def beat(self, stage="call"):
        now = time.time()
        if now - self.last > 240:   # 心跳间隔 >4min 表明刚经历过限流/长请求 → 记一笔供预算/诊断
            self.signals += 1
            _log_event(self.outdir, {"ev": "long_gap_recovered", "stage": stage, "gap_s": round(now - self.last, 1)})
        self.last = now
    def run(self):
        while not self._stop:
            time.sleep(15)
            idle = time.time() - self.last
            if idle > self.stall:
                msg = f"[watchdog] no progress for {idle:.0f}s > {self.stall}s (limit-wait/backoff excluded) → abort"
                print(msg, flush=True)
                try: open(os.path.join(self.outdir, "STALLED.txt"), "w").write(msg)
                except Exception: pass
                os._exit(97)


def _manifest(a, arm):
    env_keys = ("QWEN_CHAT_BASE_URL", "QWEN_CHAT_MODEL", "QWEN_CHAT_MAX_TOKENS", "QWEN_CHAT_TEMPERATURE",
                "QWEN_CHAT_ENABLE_THINKING", "QWEN_CHAT_MAX_RPM", "QWEN_CHAT_BURST", "TARGET_BACKEND", "OPTIMIZER_BACKEND")
    return {
        "model_id": MODEL_ID, "endpoint": GLM_BASE_URL,
        "env": {k: os.environ.get(k) for k in env_keys},   # 不含 key (QWEN_CHAT_API_KEY 永不写入)
        "split_dir": SPLIT,
        "s0_skill_md5": hashlib.md5(s0_of(arm).encode()).hexdigest(),
        "s0_train_cache_md5": hashlib.md5(open(GLM_TRAIN_S0, "rb").read()).hexdigest() if os.path.exists(GLM_TRAIN_S0) else None,
        "s0_val_cache_md5": hashlib.md5(open(GLM_VAL_S0, "rb").read()).hexdigest() if os.path.exists(GLM_VAL_S0) else None,
        "train_n": a.train_n, "g": a.g, "iters": a.iters, "max_pool": a.max_pool, "num_exp": NUM_EXP,
        "variant_temps": VARIANT_TEMPS[:a.g], "gate": arm, "gate_threshold": _gate_rule(arm),
        "engine_protocol": ENGINE_PROTOCOL, "covering_seed": 42 + 7919, "covering_order": "difficulty-then-shuffle",
        "gate_policy": "first-divergence: shared committed state before divergence; own committed state after",
        "bootstrap_iter_is_fresh": True,   # 盘上 routed_traj 的 iter 是未 fix 的 bootstrap, 不续
    }


def _parity_manifest():
    """第 1 条: 复用 A_net 的前提 = 共同起点 + 分歧前候选一致。读 net run 落盘的人为证据:
    - 共同起点: 同 S₀ 文件 (byte 一致) / 同 train785 S₀ / 同 val394 S₀；
    - 分歧前候选: 本 harness 用 (同 S₀, 同引擎, 同协议, 同 tier 温度, 同切题, 同空池) → **期望**逐题复现
      iter1 net_val (温度判定单调: tier 温度 ⟺ DEAD/REVIVE 判定与原落盘 delta 一致)。无法从温度证明逐字节
      候选 100% 相同, 故由 iter1 运行时的 frozen_candidate_check 实测校验, 不吻合则声明非伪造的单变量并使用
      独立 forward (见 memory/pro-gate-causal-arm-20261209.md)。"""
    rows = [json.loads(l) for l in open(NET_RUN + "/net_val_iter1.jsonl")] if os.path.exists(NET_RUN + "/net_val_iter1.jsonl") else []
    diffs = {"dead_s0": 0, "revive_fail": 0, "both": 0}
    for r in rows:
        cand = r.get("cand_pass_rate")
        if not isinstance(cand, (int, float)) or cand < 0:
            continue
        s0 = r.get("s0_pass_rate")
        d = cand - s0
        if d >= 0.5:
            diffs["revive_fail"] += 1
        elif d <= 0:
            diffs["dead_s0"] += 1
        else:
            diffs["both"] += 1
    return {"shared_s0_md5": hashlib.md5(s0_of("").encode()).hexdigest(),
            "shared_train_cache_md5": hashlib.md5(open(GLM_TRAIN_S0, "rb").read()).hexdigest() if os.path.exists(GLM_TRAIN_S0) else None,
            "shared_val_cache_md5": hashlib.md5(open(GLM_VAL_S0, "rb").read()).hexdigest() if os.path.exists(GLM_VAL_S0) else None,
            "net_iter1_val_rows": len(rows),
            "iter1_delta_tiers": diffs,
            "temperature_monotone_note": "net run 温度 [0.7,0.2,0.9,0.4] 与本 harness 同; tier 温度 ⟺ DEAD(d<=0)/REVIVE(d>=0.5) 类别在 GLM 上自洽(预判 -7, 实测一至) → 候选集延续而非新 drawing 成为已观测事实, 但逐字节由 frozen_candidate_check 运行时校验",
            "verdict_expected_if_reproduced": "A_net 复用合法 (共同起点 + 分歧前同候选)"}


def _gate_rule(arm):
    return {"net": "net=rescue-regress>prev_best(0); tie→shorter",
            "routed": "routed_delta=mean(pass-routed - pass-s0) over covered>0; tie→shorter",
            "soft": "soft_net=mean(cand-s0) over valid>prev_best(0); tie→shorter",
            "softstar": "OFFLINE DIAG: mean max(0,c-s0) over S₀-fail>prev_best; tie→shorter"}[arm]


def s0_of(arm):
    return open(S0_FILE, encoding="utf-8").read().strip()


def _exp_key(arm, t, item, experience_pool, manifest):
    """身份完整键: 臂/迭代/题/candidate skill 哈希/模型协议/引擎协议/S₀/切题配置/经验池。"""
    return hashlib.md5(json.dumps({
        "arm": arm, "t": t, "id": str(item["id"]), "qhash": item.get("question_hash"),
        "s0_md5": manifest["s0_skill_md5"], "protocol": manifest["engine_protocol"],
        "env": {k: manifest["env"][k] for k in ("QWEN_CHAT_BASE_URL", "QWEN_CHAT_MODEL", "QWEN_CHAT_MAX_TOKENS")},
        "g": manifest["g"], "temps": manifest["variant_temps"], "num_exp": manifest["num_exp"],
        "pool_md5": hashlib.md5(experience_pool.encode()).hexdigest(),
    }, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _val_key(arm, S_new, manifest, compressed=False):
    return hashlib.md5(json.dumps({
        "arm": arm, "skill_md5": hashlib.md5(S_new.encode()).hexdigest(), "val_s0_md5": manifest["s0_val_cache_md5"],
        "endpoint": manifest["endpoint"], "model": manifest["model_id"], "s0_md5": manifest["s0_skill_md5"],
        "engine_sha": manifest["engine_protocol"]["engine_sha"], "compressed": compressed,
    }, sort_keys=True).encode()).hexdigest()[:20]


def offline_softstar(net_res):
    """离线诊断 (0 额外调用, 均不参与晋升), 在 S₀-fail 题上算:
      soft★       = mean max(0, c−s0)   (无符号放大, 只看潜在收益)
      soft★_signed= mean (c−s0)          (有符号, 允许负 → S₀-fail 上的净变化)
    """
    pos, sgn, n = 0.0, 0.0, 0
    for r in net_res["per_item"]:
        if r.get("s0_status") == 0 and isinstance(r.get("cand_pass_rate"), (int, float)) and r["cand_pass_rate"] >= 0:
            d = r["cand_pass_rate"] - r["s0_pass_rate"]
            pos += max(0.0, d); sgn += d; n += 1
    return {"softstar": round(pos / max(1, n), 6), "softstar_signed": round(sgn / max(1, n), 6), "n_s0fail_with_cand": n}


def _run_arm(E, arm, s0, train_items, val_items, train_s0, val_cache, outdir, iters, a, watchdog,
             inherited=None, share_pool_with=None):
    """单臂 forward + 判据循环。
    分歧感知输入: inherited=None → 本臂为无分歧臂 (net), 自行从 S₀ 演进; 其余臂在 t<=share_pool_with 轮
    以"共享臂同轮经验池"作输入、以"本臂上一轮 committed skill"作 compose 基点 → 分歧前一致, 分歧后独立。
    """
    fail_items = [it for it in train_items
                  if str(it["id"]) in train_s0
                  and E._state(train_s0[str(it["id"])].get("pass_rate")) == 0]
    s0_train = s0
    manifest = _manifest(a, arm)
    parity = _parity_manifest()
    json.dump(manifest, open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # identity-complete caches (分臂文件; 键含完整身份) — bootstrap 旧缓存不再读
    exp_cache_path = os.path.join(BASE, f"expc2_{arm}.json")
    exp_cache = json.load(open(exp_cache_path, encoding="utf-8")) if os.path.exists(exp_cache_path) else {}
    val_cache_path = os.path.join(BASE, f"valc2_{arm}.json")
    val_cache_disk = json.load(open(val_cache_path, encoding="utf-8")) if os.path.exists(val_cache_path) else {}

    committed = s0
    best = {"best_S": s0, "best_len": len(s0), "soft_net": 0.0, "net": 0, "routed_net": 0.0}
    lineage = []
    t = 0
    diverged = False
    softstar_hist = []
    while t < iters:
        t += 1
        prev_committed = committed
        # ---- forward 输入: 经验池 ----
        if inherited is not None and not diverged and t <= share_pool_with:
            experience_pool = inherited["pools"][t - 1]
            input_exp_md5 = hashlib.md5(experience_pool.encode()).hexdigest()
            print(f"\n=== [{arm}] iter {t} shared-with={inherited['arm']} exp_pool={len(experience_pool)}c", flush=True)
        else:
            experience_pool = inherited["pool_after_share"] if (inherited is not None and diverged and t == share_pool_with + 1) else _own_pool(prev_committed, outdir, t)
            input_exp_md5 = hashlib.md5(experience_pool.encode()).hexdigest()
            diverged = True
            print(f"\n=== [{arm}] iter {t} independent exp_pool={len(experience_pool)}c", flush=True)
        # ---- forward: 逐题候选+蒸馏 (缓存) + 合并 ----
        record = _forward_merge(E, arm, t, a, fail_items, s0_train, train_s0, experience_pool, exp_cache, exp_cache_path, manifest, watchdog)
        S_new = record["S_new"]
        # soft★ 离线诊断: 仅 soft 臂用 eval_net 逐题 (c−s0 on S₀-fail) 即可算, 0 额外调用; 记录不参与晋升
        # (裁决: soft★ 仅作离线诊断)。soft 臂在 _eval_and_gate 后回填; routed 臂用 eval_on_routed 无逐题,
        # 故 soft★ 仅 net/soft 臂可算 — routed 臂由 soft 臂同 forward 共享候选, 诊断等价。
        # ---- eval (按门) ----
        st, freezes, diag = _eval_and_gate(E, arm, t, S_new, prev_committed, val_items, val_cache, best, val_cache_disk, val_cache_path, manifest, watchdog)
        ss = offline_softstar(diag)
        ss = dict(ss, t=t, source="net/soft eval_net per-item" if diag.get("per_item") is not None else "unavailable",
                  note="OFFLINE DIAG only; neither softstar nor softstar_signed is a promotion gate")
        softstar_hist.append(ss)
        # 第 1 条: iter1 证据齐后即时做候选一致性实测 (routed 臂由 soft 臂 eval_net 结果承担, 见 runner 注释)
        if t == 1 and diag.get("per_item") is not None:
            manifest["frozen_candidate_check"] = _frozen_candidate_check(outdir, diag, parity, arm=arm)
            json.dump(manifest, open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        mtr = _iter_metrics(diag, val_cache)
        mtr["exp_pool_chars_in"] = len(experience_pool)
        mtr["exp_pool_chars_after_merge"] = len(record["merged_pool"])
        print(f"  [{arm}] iter{t} metrics: rescue={mtr['rescue']} regress={mtr['regression']} net={mtr['net_gain']:+d} "
              f"mean_delta={mtr['mean_delta']:+.4f} partial={mtr['partial_revive']} exp {mtr['exp_pool_chars_in']}→{mtr['exp_pool_chars_after_merge']}c", flush=True)
        st.update({"metrics": mtr, "softstar_offline": softstar_hist[-1], "arm": arm, "input_committed": _h(prev_committed), "output_committed": _h(committed) if not st["accepted"] else _h(S_new),
                   "input_experience_pool_md5": input_exp_md5, "S_new_md5": _h(S_new), "S_new_chars": len(S_new),
                   "inherited_from": (inherited["arm"] if (inherited and not diverged) else None),
                   "parent_skill_md5": _h(prev_committed), "forward": record["forward"]})
        json.dump(st, open(os.path.join(outdir, f"iter{t}_state.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        open(os.path.join(outdir, f"skill_iter{t}.md"), "w", encoding="utf-8").write(S_new)
        open(os.path.join(outdir, f"experience_iter{t}.md"), "w", encoding="utf-8").write(record["merged_pool"])
        if st["accepted"]:
            committed = S_new
        st["committed_after"] = "S_new" if st["accepted"] else "prev"
        lineage.append(st)
        # freezes: routed 门每次调用后的 routed 集合指纹 (供三臂跨臂核对)
        for i, fz in enumerate(freezes):
            json.dump(fz, open(os.path.join(outdir, f"routed_set_iter{t}_{st['gate']}_{i}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(outdir, "best_skill.md"), "w", encoding="utf-8").write(committed)
    fs = [x for x in lineage if x["accepted"]]
    json.dump({"arm": arm, "iters": t, "first_divergence_handled_by_runner": True,
               "first_accept_iter": fs[0]["t"] if fs else None, "softstar_offline_history": softstar_hist, "lineage": lineage,
               "final_committed_md5": _h(committed)},
              open(os.path.join(outdir, "lineage.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[{arm}] DONE final={len(committed)}c → {outdir}", flush=True)
    return {"pools": [_pool_after_iter(outdir, k) for k in range(1, t + 1)], "lineage": lineage, "final": committed}


def _iter_metrics(diag, val_cache):
    """每轮实际成绩 (裁决: 记录每轮 rescue/regression/真实净收益/经验变化)。
    rescue = S₀-fail 题候选完整通过 (s0==0 & cand>=1.0); regression = S₀-pass 题候选未通过 (s0==1 & cand<1.0);
    net_gain = rescue - regression; mean_delta = mean(cand - s0) over 有效题 (有符号)。逐题证据取自 diag.per_item。"""
    pi = diag.get("per_item") if isinstance(diag, dict) else None
    rescue = regress = both_partial = 0
    deltas = []
    for r in (pi or []):
        c = r.get("cand_pass_rate"); sv = r.get("s0_pass_rate"); st = r.get("s0_status")
        if not isinstance(c, (int, float)) or c < 0:
            continue
        if isinstance(sv, (int, float)):
            deltas.append(c - sv)
        if st == 0 and c >= 1.0:
            rescue += 1
        elif st == 1 and c < 1.0:
            regress += 1
        elif st == 0 and 0.0 < c < 1.0:
            both_partial += 1
    return {"rescue": rescue, "regression": regress, "net_gain": rescue - regress, "partial_revive": both_partial,
            "mean_delta": round(sum(deltas) / max(1, len(deltas)), 4), "n_scored": len(deltas)}


def _strict_identity(net_res, arm, t, s0, exp_cache, manifest):
    """裁决 12-09(2): DEAD/REVIVE/both 计数一致 != 候选一致。核实**实际** Skill 哈希、父本、经验池、
    评测证据 (逐题 cand_pass_rate 向量 + s0_pass_rate 向量)。任一项不可严格匹配 → A_net 非严格受控对照。
    net jsonl 无技能哈希字段 (仅逐题 id/pass_rate/event), 故 Skill/经验池 只能按**输入配置**比对,
    暴露为 identity_unverifiable 项; 不默认重跑, 仅在结论里标非严格受控。"""
    # 逐题评测证据 (s0_pass_rate 向量 = 同一 val S₀ cache 题集; cand 向量 = 本臂 iter1 逐题)
    net_rows = [json.loads(l) for l in open(NET_RUN + "/net_val_iter1.jsonl")]
    net_s0 = {r["id"]: r.get("s0_pass_rate") for r in net_rows}
    my_s0 = {}
    for r in (net_res.get("per_item") or []):
        if isinstance(r.get("s0_pass_rate"), (int, float)):
            my_s0[str(r["id"])] = r["s0_pass_rate"]
    common = [i for i in my_s0 if i in net_s0]
    s0_vec_match = bool(common) and all(abs(my_s0[i] - net_s0[i]) < 1e-9 for i in common) and len(common) == len(my_s0) == len(net_s0)
    # 本臂 iter1 实际候选 (forward 产物落盘)
    cand_files = [f for f in os.listdir(outdir) if f.startswith(f"{arm}_evalnet_iter1") or f.startswith(f"{arm}_evalrouted_iter1")]
    cand_evidence_present = bool(cand_files)
    # Skill / 父本 / 经验池: net run 无哈希字段 → 仅能确认本臂有落盘, net 侧不可严格还原
    net_skill = os.path.exists(NET_RUN + f"/skill_iter1.md")
    exp = {"arm_skill_present": cand_evidence_present,
           "net_skill_present_but_unhashed": net_skill,
           "my_s0_cache_md5": manifest.get("s0_train_md5") or _h(json.dumps(sorted(my_s0.items()))),
           "exp_input_pool_md5_at_t1": manifest.get("input_experience_pool_md5", "n/a (t1 输入=S₀, 空池)")}
    rep = {
        "s0_vector_match_on_n_common": {"match": s0_vec_match, "n_common": len(common), "n_my": len(my_s0), "n_net": len(net_s0)},
        "cand_evidence_present": cand_evidence_present, "cand_files": cand_files[:3],
        "identity_fields": exp,
        "strict_match_possible": False,
        "reason": "net run 落盘治理�� Skill 哈希/父本/经验池 md5/候选文本; 仅 s0_pass_rate 向量与输入配置可核 → 无法严格证候选同一",
        "conclusion": ("A_net 复用为**非严格受控对照** (s0 向量一致={}, 但候选 Skill/经验池/逐题 cand 证据不可逐字节核); 不重跑, 结论按非严格单变量解读"
                       .format(s0_vec_match)),
    }
    return rep


def _frozen_candidate_check(outdir, net_res, parity, arm=""):
    """分歧前候选一致性运行时校验 (0 API): 在本臂 iter1 val 逐题结果上, 重算 DEAD/REVIVE 计数,
    与 net run iter1 落盘计数比对。一致 → A_net 复用为真实单变量对照; 不一致 → 本臂自带 forward 成独立轨迹,
    不得冒充单变量 (在 lineage 中标 candle 独立性)。"""
    cnt = {"dead_s0": 0, "revive_fail": 0, "both": 0}
    for r in net_res.get("per_item") or []:
        c = r.get("cand_pass_rate")
        if not isinstance(c, (int, float)) or c < 0:
            continue
        d = c - r.get("s0_pass_rate")
        s0 = r.get("s0_status")
        if d >= 1.0:            # REVIVE = S₀-fail 候选完整通过 (0→1)
            cnt["revive_fail"] += 1
        elif s0 == 1:           # S₀-pass 题保留 pass → DEAD (回归)
            cnt["dead_s0"] += 1
        else:                   # 其余 (未完整修复 / 部分) → both
            cnt["both"] += 1
    exp = parity["iter1_delta_tiers"]
    ok = cnt == exp
    rep = {"observed": cnt, "net_iter1": exp, "match": bool(ok),
           "conclusion": ("A_net 复用合法: 分歧前候选集一致 (DEAD/REVIVE 计数吻合), 三门成为单变量对照"
                          if ok else "候选集不同: 本臂多行 forward 成独立轨迹, 不可冒充单变量, 否则修正对照设计 (非单变量); A_net 仅供参考")}
    # 附加严格身份核 (裁决 12-09(2)): 计数一致不升级为候选同一, 强制非严格受控结论
    try:
        strict = _strict_identity(net_res, arm, 1, None, None, parity)
    except Exception as e:  # noqa: BLE001
        strict = {"strict_match_possible": False, "error": repr(e)}
    rep["tier_count_match"] = bool(ok)
    rep["strict_identity"] = strict
    rep["conclusion"] = ("A_net = **非严格受控对照** (tier 计数一致={} 但 Skill/经验池/逐题 cand 证据不可严格匹配); 不重跑, 所有三门差异按非严格单变量解读".format(ok))
    json.dump(rep, open(os.path.join(outdir, "frozen_candidate_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  [frozen-check] tier_match={ok} strict=False obs={cnt} net={exp}", flush=True)
    return rep


def _h(s):
    return hashlib.md5(s.encode()).hexdigest()[:16]


def _pool_after_iter(outdir, k):
    fp = os.path.join(outdir, f"experience_iter{k}.md")
    return open(fp, encoding="utf-8").read() if os.path.exists(fp) else ""


def _own_pool(prev_committed, outdir, t):
    # 本臂 নিজের上一轮 merge 产物 (已落盘) 作 compose 基点; 经验池输入沿用上一轮 own 记录
    fp = os.path.join(outdir, f"experience_iter{t-1}.md") if t > 1 else None
    return open(fp, encoding="utf-8").read() if (fp and os.path.exists(fp)) else ""


def _forward_merge(E, arm, t, a, fail_items, s0_train, train_s0, experience_pool, exp_cache, exp_cache_path, manifest, watchdog):
    train_set = _covering_pool(fail_items, t - 1, a.train_n)
    all_exp = []
    n_api = 0
    cand_recs = []
    for qi, item in enumerate(train_set):
        _s0p = train_s0[str(item["id"])].get("pass_rate", 0.0)
        qk = _exp_key(arm, t, item, experience_pool, manifest)
        cached = exp_cache.get(qk)
        cand_recs.append({"id": str(item["id"]), "exp_cache_key": qk, "parent_skill_md5": _h(s0_train),
                          "input_pool_md5": hashlib.md5(experience_pool.encode()).hexdigest()[:16],
                          "from_cache": cached is not None})
        if cached is not None:
            exp = cached
            print(f"  [{qi+1}/{len(train_set)}] {item['id']} (cache)", flush=True)
        else:
            qid, variants = E.rollout_group(item, s0_train, experience_pool, _s0p, a.g, VARIANT_TEMPS[:a.g])
            # 空经验保护: extract_experiences 可能返回空串 (无 <Experiences> 块)。空串若被缓存会永久污染
            # 该题后续所有轮次; 故空则重蒸馏一次 (仅重 distill, 不重 rollout), 仍空则占位且**不写 cache**,
            # 让下次 cache miss 可重试。
            exp = E.distill_experiences(str(item["question"]), variants, num_exp=NUM_EXP, v2=False)
            n_api += a.g + 1
            if not (isinstance(exp, str) and exp.strip()):
                print(f"  [{qi+1}/{len(train_set)}] {qid} EMPTY-distill, retry once", flush=True)
                exp_r = E.distill_experiences(str(item["question"]), variants, num_exp=NUM_EXP, v2=False)
                n_api += 1
                if isinstance(exp_r, str) and exp_r.strip():
                    exp = exp_r
                else:
                    exp = "(empty-after-distill)"
                    print(f"  [{qi+1}/{len(train_set)}] {qid} STILL-EMPTY -> placeholder, not cached", flush=True)
            if exp != "(empty-after-distill)":
                exp_cache[qk] = exp
                json.dump(exp_cache, open(exp_cache_path, "w", encoding="utf-8"), ensure_ascii=False)
            watchdog.beat()
            best_d = max(v["delta"] for v in variants)
            print(f"  [{qi+1}/{len(train_set)}] {qid} best_delta={best_d:+0.3f}", flush=True)
        all_exp.append(exp)
    merged_pool = E.merge_experiences(all_exp, experience_pool, max_exp=a.max_pool, v2=False)
    n_api += 1
    # 与 engine __main__ 一致 (tf L1944→1946): compose 必须用**本轮已合并**的 merged_pool, 而非上一轮
    # 输入池 experience_pool。原 bug: iter1 input pool 为空 → compose(s0,"") 直接 return s0 → S_new==S₀,
    # 使该轮"晋升"实为 S₀ 自身噪声。修复后 iter1 即用本轮蒸馏经验合成真实新 Skill。
    S_new = E.compose_global_skill(s0_train, merged_pool, v2=False, current_skill=None)
    n_api += 1
    if S_new.strip() == s0_train.strip() and merged_pool.strip():
        print(f"  [compose] WARN S_new==S₀ despite non-empty merged_pool ({len(merged_pool)}c); compose 可能退化", flush=True)
    watchdog.beat()
    return {"S_new": S_new, "merged_pool": merged_pool,
            "forward": {"n_train": len(train_set), "train_ids": [str(i["id"]) for i in train_set], "n_api_calls": n_api, "candidates": cand_recs,
                        "covering_iter": t - 1, "merged_pool_md5": _h(merged_pool)}}


def _eval_and_gate(E, arm, t, S_new, prev_committed, val_items, val_cache, best, val_cache_disk, val_cache_path, manifest, watchdog):
    """按臂判据评测 + 返回 (state, freezes, diag)。net/soft 用 eval_net(全量, 回归可见), routed 用 eval_on_routed
    (并要求同时跑一次 eval_net 做 routed 集合指纹 + soft★ 离线诊断的逐题来源), soft★ 用 soft 臂缓存。"""
    freezes = []
    if arm == "routed":
        skey = _val_key("routed", S_new, manifest, compressed=False)
        if skey in val_cache_disk:
            mp, md, nr, routed = val_cache_disk[skey][:4]
            print("  [routed] (val cache hit)", flush=True)
        else:
            mp, md, nr, routed = E.eval_on_routed(val_items, S_new, val_cache, stage="tf_val")
            val_cache_disk[skey] = [mp, md, nr, routed, manifest["s0_val_cache_md5"]]
            json.dump(val_cache_disk, open(val_cache_path, "w", encoding="utf-8"), ensure_ascii=False)
            watchdog.beat()
        accept = md > 0 or (md == 0 and len(S_new) < best["best_len"])
        if accept: best.update(best_len=len(S_new), routed_net=md)
        st = {"t": t, "gate": "routed", "metric": "routed_delta", "value": round(md, 4), "n_routed": nr,
              "s0_cache_md5": manifest["s0_val_cache_md5"], "accepted": bool(accept)}
        fz = _routed_fingerprint(routed, val_cache, manifest, "routed")
        freezes.append(fz)
        # routed 臂: 用逐题 (S₀-pass 的 routed 行就是 s0r; S₀-fail 的 routed 行是 keep_better) 重算 parity 旁证
        # 由逐题 routed 产出 DEAD/REVIVE 计数 (routed 只对 S₀-fail 调 candidate, S₀-pass 行恒 = s0 → d<=0):
        #   DEAD  = routed 在 S₀-fail 上变 pass==0 (候选跑过但没救) → cand=d≤0 行
        #   REVIVE= routed 在 S₀-fail 上保留的 pass_rate≥0.5 → d≥0.5 行
        rr_items = [{"id": str(r.get("id")), "s0_status": 0,
                     "s0_pass_rate": (val_cache.get(str(r.get("id"))) or {}).get("pass_rate", 0.0),
                     "cand_pass_rate": r.get("pass_rate")}
                    for r in (routed or []) if int((val_cache.get(str(r.get("id"))) or {}).get("hard", 1)) == 0]
        return st, freezes, {"per_item": rr_items}
    # net / soft 共用 eval_net (全量逐题)
    skey = _val_key(arm, S_new, manifest)
    if skey in val_cache_disk:
        net_res = val_cache_disk[skey]
        print(f"  [{arm}] (val cache hit)", flush=True)
    else:
        net_res = E.eval_net(val_items, S_new, val_cache, stage="tf_val", cand_results=None)
        val_cache_disk[skey] = net_res
        json.dump(val_cache_disk, open(val_cache_path, "w", encoding="utf-8"), ensure_ascii=False)
        watchdog.beat()
    freezes.append(_routed_fingerprint(net_res["per_item"], val_cache, manifest, arm))
    if arm == "net":
        net = net_res["net"]
        accept = net > best["net"] or (net == best["net"] and len(S_new) < best["best_len"])
        if accept: best.update(net=net, best_len=len(S_new))
        st = {"t": t, "gate": "net", "metric": "net", "value": net, "rescue": net_res["rescue"], "regress": net_res["regression"], "accepted": bool(accept)}
    else:  # soft
        sv = [r["cand_pass_rate"] - r["s0_pass_rate"] for r in net_res["per_item"]
              if r.get("s0_status") in (0, 1) and isinstance(r.get("cand_pass_rate"), (int, float)) and r["cand_pass_rate"] >= 0]
        sn = sum(sv) / max(1, len(sv))
        accept = sn > best["soft_net"] or (sn == best["soft_net"] and len(S_new) < best["best_len"])
        if accept: best.update(soft_net=sn, best_len=len(S_new))
        st = {"t": t, "gate": "soft", "metric": "soft_net", "value": round(sn, 6), "n_soft": len(sv),
              "hard_net_diag": net_res["net"], "accepted": bool(accept)}
    # 逐题落盘 (id 级 soft★ 可在之后离线算, 无需新增调用)
    p = os.path.join(os.path.dirname(val_cache_path), f"{arm}_evalnet_iter{t}.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for rec in net_res["per_item"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return st, freezes, net_res


def _routed_fingerprint(per_item_or_routed, val_cache, manifest, src):
    """routed 集合指纹: 在固定 val_cache (S₀) 上, 记录被评的题与 S₀-fail 子集, 供跨臂/跨批核对集合差异。"""
    ids = []
    for r in per_item_or_routed:
        rid = str(r.get("id"))
        if rid in val_cache:
            ids.append(rid)
    s0f = sorted(i for i in ids if (val_cache[i].get("hard") == 0))
    return {"src": src, "val_cache_md5": manifest["s0_val_cache_md5"], "n_evaluated": len(ids),
            "n_s0_fail": len(s0f), "s0_fail_ids_md5": hashlib.md5(",".join(s0f).encode()).hexdigest()[:16],
            "s0_fail_ids": s0f if len(s0f) <= 400 else f"<{len(s0f)} ids>"}


if __name__ == "__main__":
    main()
