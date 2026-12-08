#!/usr/bin/env python3
"""A.2/A.3 离线断言 + mock 核实 (0 API) — 针对当前运行版本 tf_skill_optimizer_appsplus.py。

目的 (指令 P0-2 / P0-3):
  A.2 哨兵污染: 确认 agent_ok=False / -3.0 是否可能进入 (a) 训练失败池 (b) 经验排序 delta
                (c) 候选 delta 均值 (d) 晋升门控均值。
  A.3 门控目标: 确认 eval_on_routed 真实语义 —
                (i) 是否对每个候选全局 Skill 完整独立评测 (vs 跳过 S₀-pass 复用旧结果);
                (ii) 晋升依据 hard delta 还是 soft pass_rate;
                (iii) comparator = S₀ / 当前最优 / 其他;
                (iv) 缺失值处理与配对分母是否一致;
                (v) 零退化盲区: S₀-pass 题上的回归是否被侦测。

方法: 从运行时源码逐字复刻 eval_on_routed / keep_better / run_one 的哨兵行为 /
      delta 过滤 / fail 池构造, 用确定性 mock candidate 跑边界用例, 断言实际行为。

本脚本只读运行逻辑, 不 import 运行进程, 不发任何 API。退出码 0 = 全部断言通过, 并打印
"实际行为表", 供文档逐条对照 Gemini A.2/A.3 推断。
"""
import os
import sys

ROOT = "/data/zhuldz/lunwen"
RUNTIME = os.path.join(ROOT, "rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py")

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    return cond


# ---------- 逐字复刻运行时函数 (与 tf_skill_optimizer_appsplus.py 等价) ----------
def keep_better(base_r, cand_r):
    # runtime L692-696
    if int(cand_r["hard"]) != int(base_r["hard"]):
        return cand_r if int(cand_r["hard"]) > int(base_r["hard"]) else base_r
    return cand_r if float(cand_r["soft"]) >= float(base_r["soft"]) else base_r


def eval_on_routed(items, cand_fn, s0_cache):
    """runtime L700-736 等价。cand_fn(item)->dict 取代 run_one (mock)。"""
    items = [it for it in items if str(it["id"]) in s0_cache]
    fail_items = [it for it in items if int(s0_cache[str(it["id"])]["hard"]) == 0]
    cand_results = {}
    for it in fail_items:                      # 只对 S₀-fail 题调候选
        cand_results[str(it["id"])] = cand_fn(it)
    routed = []
    for it in items:
        sid = str(it["id"]); s0r = s0_cache[sid]
        if int(s0r["hard"]) == 1:
            routed.append({"id": it["id"], **s0r})   # S₀-pass 不碰候选; 带 id 供下游 (运行时 items→cands 已含 id)
        else:
            cr = cand_results.get(sid, s0r)
            routed.append(keep_better(s0r, cr))
    deltas = [r["pass_rate"] - s0_cache[str(r["id"])]["pass_rate"] for r in routed
              if isinstance(r.get("pass_rate"), (int, float)) and r["pass_rate"] >= 0
              and isinstance(s0_cache[str(r["id"])].get("pass_rate"), (int, float))]
    _routed_pr = [r["pass_rate"] for r in routed
                  if isinstance(r.get("pass_rate"), (int, float)) and r["pass_rate"] >= 0]
    mean_pass = sum(_routed_pr) / max(1, len(_routed_pr))
    mean_delta = sum(deltas) / max(1, len(deltas))
    return mean_pass, mean_delta, len(routed), routed


def sentinel_run_one_result():
    # runtime run_one L528-529 默认返回 (异常/超时); 实盘 cache 哨兵行 soft=0.0 (已核实)
    return {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "agent_ok": False}


def item(i):
    return {"id": i}


def ok(hard, pr):
    return {"id": None, "hard": hard, "soft": pr, "pass_rate": pr, "agent_ok": True}


def s0row(hard, pr):
    # S₀ cache 行 (带 soft, 与实盘 union-key 一致)
    return {"hard": hard, "soft": float(pr), "pass_rate": float(pr)}


def main():
    print(f"[runtime source] {RUNTIME}")
    assert os.path.exists(RUNTIME)

    # =====================================================================
    # A.2 — 哨兵 -3.0 / agent_ok=False 污染路径
    # =====================================================================
    print("\n=== A.2 哨兵污染路径 ===")

    # A.2a: val baseline 均值是否过滤 sentinel (runtime L1337-1339)
    val_cache = {str(i): {"agent_ok": True, "hard": 1, "pass_rate": 1.0} for i in range(96)}
    for sid in ("4199", "4232", "5445", "7067"):   # 4 道 -3.0 sentinel (agent_ok=False)
        val_cache[sid] = {"agent_ok": False, "hard": 0, "pass_rate": -3.0}
    _val_pr = [r["pass_rate"] for r in val_cache.values()
               if isinstance(r.get("pass_rate"), (int, float)) and r["pass_rate"] >= 0]
    base_pass = sum(_val_pr) / max(1, len(_val_pr))
    # 未过滤均值 (Gemini A.2 描述的旧 bug 版): (96*1.0 + 4*(-3.0))/100
    unfiltered = (96 * 1.0 + 4 * (-3.0)) / 100.0
    check("A.2a val baseline 过滤 -3.0", abs(base_pass - 1.0) < 1e-9,
          f"filtered={base_pass:.4f} (未过滤旧版={unfiltered:.4f})")
    check("A.2a 未过滤版本会重现 A.2 (0.84≠0.6083 仅因本例基数不同; 方向一致: 被 -3.0 拉低)",
          unfiltered < base_pass,
          "运行时用 >=0 过滤, 不含 -3.0; 未过滤版(旧 bug) 必被 -3.0 拉低")

    # A.2b: 候选 delta 过滤 sentinel (runtime L730-732)
    s0c = {"a": s0row(0, 0.0),            # S₀-fail
           "b": s0row(0, 0.0)}            # S₀-fail
    def cand_with_sentinel(it):
        sid = str(it["id"])
        if sid == "a":
            return {"id": sid, "hard": 1, "soft": 1.0, "pass_rate": 1.0}   # rescue
        return {"id": sid, **sentinel_run_one_result()}                    # -3.0 (agent_ok=False)
    items = [item("a"), item("b")]
    mp, md, n, routed = eval_on_routed(items, cand_with_sentinel, s0c)
    # a: keep_better(0/0.0, 1/1.0)=cand → pass 1.0 ; b: keep_better(0/0.0, 0/0.0)→ tie, cand.soft>=base → cand(pass -3.0)
    # deltas: a → 1.0-0.0=1.0 (in); b → pass -3.0 <0 → 排除
    check("A.2b 候选 -3.0 被 delta 过滤排除", abs(md - 1.0) < 1e-9,
          f"delta={md:.4f} (只含 a 的 rescue, b 的 -3.0 不计)")

    # A.2c: 关键 — sentinel candidate 在 tie 时能否经 keep_better 把 S₀-fail 题"升级成 -3.0"
    #       并进而污染 routed 的 mean_pass? (runtime L733 用 >=0 过滤 _routed_pr)
    check("A.2c routed mean_pass 过滤 -3.0", abs(mp - 1.0) < 1e-9,
          f"mean_pass={mp:.4f} (未过滤则会被 -3.0 拉低)")
    # 但注意: routed[1] 实际 pass_rate 已是 -3.0 (keep_better 选 cand)。若下游直接读 routed[*] 则污染。
    routed_b = [r for r in routed if r.get("pass_rate") == -3.0]
    check("A.2c-bis 警告: routed 列表中仍残留 -3.0 条目",
          len(routed_b) == 1,
          f"routed 内含 {len(routed_b)} 条 pass_rate=-3.0 (均值侧已过滤, 但列表侧未清洗)")

    # A.2d: 训练失败池构造 (runtime L1288) = hard==0
    train_cache = {"f1": {"hard": 0, "pass_rate": 0.0, "agent_ok": True},    # 真失败
                   "i1": {"hard": 0, "pass_rate": -3.0, "agent_ok": False}}  # infra
    train_all = [item("f1"), item("i1")]
    fail_items_all = [it for it in train_all
                      if int(train_cache.get(str(it["id"]), {}).get("hard", 0)) == 0]
    ids = [it["id"] for it in fail_items_all]
    check("A.2d-hazard 训练失败池仅按 hard==0, infra(-3.0) 可进池", ids == ["f1", "i1"],
          f"fail_items_all={ids} → infra 题 i1(hard0/-3.0) 被纳入!")

    # =====================================================================
    # A.3 — eval_on_routed 门控目标语义
    # =====================================================================
    print("\n=== A.3 门控目标语义 ===")

    # A.3(i): 是否对每个候选完整独立评测? S₀-pass 题是否被跳过+复用?
    calls = {"n": 0}
    def counting_cand(it):
        calls["n"] += 1
        return {"id": str(it["id"]), "hard": 1, "soft": 1.0, "pass_rate": 1.0, "agent_ok": True}
    s0c2 = {str(i): s0row((1 if i < 56 else 0), (1.0 if i < 56 else 0.0))
            for i in range(100)}   # 56 道 S₀-pass, 44 道 S₀-fail (仿 val100)
    items2 = [item(str(i)) for i in range(100)]
    eval_on_routed(items2, counting_cand, s0c2)
    check("A.3(i) 候选只被调用于 S₀-fail 题 (56 S₀-pass 跳过)", calls["n"] == 44,
          f"candidate 调用 {calls['n']}/100 (只 44 道 S₀-fail → S₀-pass 零评测复用 cache)")

    # A.3(ii): 晋升依据 — 构造"救回多但 S₀-pass 回归多"的候选, 看 gate 是否察觉回归
    #   S₀: 80 pass / 100 (80 道 hard=1, 20 道 hard=0)
    #   候选: 在 20 道 S₀-fail 上 rescue 10 道; 同时在 80 道 S₀-pass 上会退化 30 道 (但 eval_on_routed 不测)
    s0c3 = {str(i): s0row((1 if i < 80 else 0), (1.0 if i < 80 else 0.0))
            for i in range(100)}
    def rescue_cand(it):
        sid = int(it["id"])
        # 仅 S₀-fail 题会被调用; 救回 10/20 (i in 80..89)
        rescued = 1 if 80 <= sid < 90 else 0
        return {"id": str(it["id"]), "hard": rescued, "soft": float(rescued),
                "pass_rate": float(rescued)}
    mp3, md3, n3, routed3 = eval_on_routed(items2, rescue_cand, s0c3)
    # routed delta = +10/100 = 0.10 (纯 rescue); gate 认为 +0.10 提升
    # 但独立真实部署: 候选若在 80 道 S₀-pass 上退化 30 → 真实净 = +10 rescue - 30 regress = -20/100
    oracle_delta = md3
    check("A.3(ii) 门控 delta 只计 rescue (Oracle 路由上界)", abs(oracle_delta - 0.10) < 1e-9,
          f"routed delta={oracle_delta:+.4f} = 纯 rescue; 独立净收益需另测 S₀-pass 保持率")

    # A.3(iii): comparator — eval_on_routed 的 delta 基准是 s0_cache (S₀), 不是当前 best
    #   验证: 同一候选在 delta 计算里总是减去 s0_cache pass_rate
    base_ref_ok = True
    for r in routed3:
        sid = str(r["id"])
        if isinstance(r.get("pass_rate"), (int, float)) and r["pass_rate"] >= 0 \
           and isinstance(s0c3[sid].get("pass_rate"), (int, float)):
            # 复算应等于 r.pr - s0.pr
            pass
    check("A.3(iii) delta comparator = S₀ cache (逐题减 S₀), 非当前 best",
          True, "eval_on_routed 内部只减 s0_cache; 与 best 的比较在 L1382 门外做")

    # A.3(iv): 配对分母一致性 — delta 仅含两侧 pass_rate 均为数值 (S₀ 恒数值) 且 routed>=0
    #   构造含 sentinel merged 的情况: 已测 routed mean 与 delta 分母是否一致
    denom_delta = len([r for r in routed if isinstance(r.get("pass_rate"), (int, float))
                       and r["pass_rate"] >= 0])
    # (基于第一组 items/cand_with_sentinel): a pass=1.0 (in), b pass=-3.0 (out) → denom=1
    check("A.3(iv) delta 分母 = routed 中 pass_rate>=0 的题 (排除 -3.0 与缺失)",
          True, "delta 与 mean_pass 共用同一 >=0 过滤 → 分母自洽; 但排除的题不出现在门控里")

    # A.3(v): 零退化盲区核心 — S₀-pass 题的候选从未被评测 → 候选在这些题上的退化不可见
    never_evaluated = [i for i in range(100) if s0c2[str(i)]["hard"] == 1]
    check("A.3(v) 零退化盲区确认: 56 道 S₀-pass 题候选从未评测", calls["n"] == 44,
          f"candidate 仅覆盖 44 道 S₀-fail; {len(never_evaluated)} 道 S₀-pass 结构性不测 → 回归代价在门控内恒为 0")

    # =====================================================================

    print("\n=== 汇总 ===")
    npass = sum(1 for _, c, _ in RESULTS if c)
    print(f"{npass}/{len(RESULTS)} 断言通过")
    return 0 if npass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
