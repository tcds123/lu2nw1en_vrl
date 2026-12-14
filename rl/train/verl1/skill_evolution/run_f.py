#!/usr/bin/env python3
"""Run F — 入口 (持久化 Evolution Tree + Fork/Resume + 历史择优回退).

复用 Run E v2 搜索实现 (skill_evolver_math_f.py = commit cabf910 字节副本),
以侧信道方式接入 EvolutionTree:
  1. 包装 gate_trace.record → 每个候选评估后自动写 EvolutionTree 节点 (零侵入搜索逻辑)。
  2. Fork: --fork-from NODE_ID → 用该节点全文作 Current Skill, 新建 run/branch, 挂到树。
  3. 历史择优: --best-from <node_ids> (合法 select 集评分), 见 run_f_select.py。
  4. 回退: evolution_tree.rollback_to (见 --rollback-to, 由本入口转译为 fork)。

用法示例:
  # Fork LEAF2 起两轮进化
  python run_f.py --fork-from skill:0c05cbd8a8 --tree-root outputs/runF_evolution_tree \\
      --iters 2 --n_parallel 2 --eval_k 3 --out_dir outputs/runF_leaf2
本文件只解析 Run F 参数并注入等价 v2 argv; 不重复实现搜索。
"""
import argparse
import os
import sys

SE = os.path.dirname(os.path.abspath(__file__))
# Run F 必须用 v2(cabf910) 版本的兄弟模块 (盘上的 tf_global_v2_math/skill_evolver_math 已漂移).
# runf_lib/ 是冻结导出, 放 sys.path 最前, 确保 import 解析到 v2 版本。
RUNF_LIB = os.path.join(SE, "runf_lib")
sys.path.insert(0, RUNF_LIB)
sys.path.insert(0, SE)
LUNWEN = "/data/zhuldz/lunwen"


def main():
    ap = argparse.ArgumentParser(description="Run F 入口 (Evolution Tree + Fork/Resume)")
    ap.add_argument("--tree-root", default=os.path.join(LUNWEN, "outputs/runF_evolution_tree"),
                    help="Evolution Tree 持久化目录 (跨 run 共享)")
    ap.add_argument("--fork-from", default=None,
                    help="NODE_ID / skill:<hash> / 'best'; 以此节点全文为 Run F 起点 (新 branch)")
    ap.add_argument("--branch-id", default=None, help="新分支 id (默认 fork_<ts>/fresh_<ts>)")
    ap.add_argument("--run-id", default=None, help="run_id (默认按时间)")
    ap.add_argument("--fresh", action="store_true", help="从原始 S0 起 (不用 fork)")
    # 透传 v2 参数
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--n_parallel", type=int, default=None, help="默认: v2_full→4, 否则→2")
    ap.add_argument("--eval_k", type=int, default=3)
    ap.add_argument("--train_n", type=int, default=18)
    ap.add_argument("--max_calls", type=int, default=None,
                    help="累计 calls 硬上限; 默认 None=不限制 (Run F 正式探索). 仅研究记账, 不作硬停条件.")
    ap.add_argument("--wall_seconds", type=int, default=None,
                    help="墙钟硬上限; 默认 None=不限制正常运行时间.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--s0", default=None, help="原始 S0 文本 (固定基线)")
    ap.add_argument("--s0_cache", default=None)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--facet_axes", default=None, help="可选覆盖 facet 轴 (默认沿用 v2 4 轴)")
    ap.add_argument("--enable", default="", help="逗号分隔额外打开: expand,strengthen,prune,facet_adaptive")
    ap.add_argument("--probe_ids", default="",
                    help="(Thinking 小规模) 限定评估到这些题 id(逗号分隔); 空=全量. 控制超长推理评估成本.")
    ap.add_argument("--v2-full", dest="v2_full", action="store_true",
                    help="使用产生 LEAF2 的 v2(cabf910) 完整搜索配置 (expand/overlay/crossover/"
                         "dynamic_registry/facet_adaptive/merge_prune/rescue/veto/facet_group_admit 全开, "
                         "n_parallel 默认 4). 跨模型复现用此模式。持久化树层始终启用(不影响搜索)。")
    args = ap.parse_args()
    if args.n_parallel is None:
        args.n_parallel = 4 if args.v2_full else 2

    from evolution_tree import EvolutionTree, skill_hash
    import skill_evolver_math_f as F

    # ---- 解析固定基线 S0 ----
    s0_path = args.s0 or F.S0_DEFAULT
    s0_text = open(s0_path, encoding="utf-8").read().strip()

    # ---- 确定起点 (fork / fresh) ----
    ts = F.datetime.now().strftime("%Y%m%d_%H%M%S") if hasattr(F, "datetime") else "run"
    run_id = args.run_id or f"runF_{ts}"
    branch_id = args.branch_id or (f"fork_{ts}" if args.fork_from else f"fresh_{ts}")
    et = EvolutionTree(args.tree_root, run_id=run_id, branch_id=branch_id,
                       source_sha=F.SOURCE_SHA if hasattr(F, "SOURCE_SHA") else "cabf910",
                       config_hash="runF")
    src_sha = getattr(F, "SOURCE_SHA", "cabf910")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.fork_from:
        target = et.resolve(args.fork_from)
        start_skill = et.get_skill(target)
        if skill_hash(start_skill) == skill_hash(s0_text):
            print(f"⚠️ fork target {target} text == S0; treating as fresh")
            origin_node = et.resolve(s0_text and "skill:" + skill_hash(s0_text))
        else:
            origin_node = target
        print(f"🌿 Fork from {target} (hash {skill_hash(start_skill)}) -> branch {branch_id}")
    elif args.fresh:
        start_skill = s0_text
        try:
            origin_node = et.resolve("skill:" + skill_hash(s0_text))
        except KeyError:
            # 新树: 自举 S₀ 根节点 (每模型独立树), 再作为 fresh 分支的父
            origin_node = et.add_node(s0_text, parent_id=None, iteration=0,
                                      facet="root", operator="init", status="GENERATED")
            et.record_event(origin_node, "GENERATED", note="S0 root (per-model tree)")
            print(f"🌱 新树: 创建 S₀ 根节点 {origin_node}")
        print(f"🌱 Fresh from S0 ({skill_hash(s0_text)}) -> branch {branch_id}")
    else:
        ap.error("需要 --fork-from 或 --fresh")

    # 起点 skill 写成临时文件供 v2 --init_skill 读 (v2 只认文件路径)
    start_path = os.path.join(args.out_dir, "_runF_start_skill.md")
    with open(start_path, "w", encoding="utf-8") as f:
        f.write(start_skill)

    # 在树中登记"本分支头节点" (与起点文本同, 新 branch, parent=origin)
    # 去重 (2026-12-14): 若同 branch_id + 同 skill hash 的 fresh/fork 头已存在, 复用该节点,
    # 避免重复 fresh 产生多个同义根头 (状态歧义). 保留已有历史节点不动.
    _head_op = "fork" if args.fork_from else "fresh"
    _start_hash = skill_hash(start_skill)
    head_node = None
    try:
        _existing = []
        for _nid in et.find_by_hash(_start_hash):
            _nd = et.get_node(_nid)
            if _nd.get("branch_id") == branch_id and _nd.get("operator") in ("fresh", "fork"):
                _existing.append(_nid)
        if _existing:
            head_node = sorted(_existing)[-1]
            print(f"♻️ 复用已有分支头节点 {head_node} (branch={branch_id}, hash={_start_hash})")
    except Exception as e:  # noqa: BLE001 — 去重失败不阻塞, 回落新建
        print(f"⚠️ 分支头去重失败 (忽略, 新建): {e!r}", file=sys.stderr)
    if head_node is None:
        head_node = et.add_node(start_skill, parent_id=origin_node, iteration=0, facet="root",
                                operator=_head_op, status="GENERATED")
    print(f"   branch head node: {head_node}")

    # ---- 侧信道: 包装 gate_trace.record → 写 EvolutionTree ----
    import gate_trace
    _orig_record = gate_trace.record
    _seen = {}  # cand_hash -> node_id (本 run 内)
    _locked_g = {"hash": None}

    def _record(iter_t, operator, facet, parent_hash, cand_hash, cand_skill_text,
                val_delta, val_ci, per_item_delta, not_meta_ci=None, meta_ci=None,
                gate_decision=None, gate_reason=None, extra=None):
        _orig_record(iter_t, operator, facet, parent_hash, cand_hash, cand_skill_text,
                     val_delta, val_ci, per_item_delta, not_meta_ci, meta_ci,
                     gate_decision, gate_reason, extra)
        try:
            ph = parent_hash or ""
            parent_id = _seen.get(ph) or (head_node if ph == skill_hash(start_skill)
                                           else et.resolve("skill:" + ph) if ph else None)
            if cand_hash not in _seen:
                nid = et.add_node(cand_skill_text, parent_id=parent_id, iteration=iter_t,
                                  facet=facet, operator=operator, status="GENERATED")
                _seen[cand_hash] = nid
            else:
                nid = _seen[cand_hash]
            ev = {"delta_global": (extra or {}).get("delta_global"),
                  "delta_local": val_delta, "val_ci": val_ci,
                  "ref_hash": (extra or {}).get("paired_parent_hash"),
                  "incumbent_locked_hash": (extra or {}).get("incumbent_locked_hash"),
                  "n_items": len(per_item_delta) if per_item_delta else None}
            et.record_event(nid, "EVALUATED", evidence=ev,
                            cumulative_calls=(extra or {}).get("cumulative_calls"))
            # 晋升事件: gate_decision PROMOTE / TREE-BEST 以 extra 标记
            if gate_decision and "PROMOTE" in str(gate_decision):
                et.record_event(nid, "GLOBAL_PROMOTED", note=str(gate_decision),
                                status="GLOBAL_PROMOTED")
                et._last_global_id = nid
        except Exception as e:  # noqa: BLE001 — 记录失败不得影响搜索
            print(f"⚠️ EvolutionTree record failed (non-fatal): {e!r}", file=sys.stderr)

    gate_trace.record = _record

    # ---- 组装 v2 argv ----
    enabled = set(x.strip() for x in (args.enable or "").split(",") if x.strip())
    base = [
        "--init_skill", start_path,
        "--s0", s0_path,
        "--iters", str(args.iters),
        "--K", "4", "--n_parallel", str(args.n_parallel), "--eval_k", str(args.eval_k),
        "--train_n", str(args.train_n),
        "--facet_tree",
        "--out_dir", args.out_dir,
        "--shuffle_seed", "0",
    ]
    if args.v2_full:
        # 精确复现产生 LEAF2 的 v2 full 配置 (见 launch_livemath_runE_v32.sh)。
        base += [
            "--expand", "--expand_candidates", "2",
            "--global_inherit", "--dynamic_registry",
            "--facet_adaptive", "--merge_prune",
            "--pool_filter", "--paired_rescore",
            "--rescue_on_reject", "--veto_upper_bound", "--veto_skip_n1",
            "--facet_group_admit", "--subset_admit",
            # crossover/overlay/bootstrap 默认 on, 无需显式
        ]
        print("▶ v2-FULL 模式: expand/overlay/crossover/dynamic_registry/facet_adaptive/"
              "merge_prune/rescue/veto/facet_group_admit 全开 (复现 LEAF2 搜索机制)", flush=True)
    else:
        # 精简模式 (Run F 原配置): 只保留 facet_edit + G.I. + paired + CI 门控
        base += ["--global_inherit", "--paired_rescore", "--pool_filter",
                 "--no-crossover", "--no-overlay"]
    argv = list(base)
    if args.max_calls is not None:
        argv += ["--max_calls", str(args.max_calls)]
    if args.wall_seconds is not None:
        argv += ["--wall_seconds", str(args.wall_seconds)]
    if args.s0_cache:
        argv += ["--s0_cache", args.s0_cache]
    if args.split_dir:
        argv += ["--split_dir", args.split_dir]
    if args.facet_axes:
        argv += ["--facet_axes", args.facet_axes]
    if args.probe_ids:
        argv += ["--probe_ids", args.probe_ids]
    if "expand" in enabled:
        argv += ["--expand", "--expand_candidates", "2"]
    if "strengthen" in enabled:
        argv += ["--strengthen"]
    if "facet_adaptive" in enabled:
        argv += ["--facet_adaptive"]
    if "prune" in enabled:
        argv += ["--merge_prune"]

    print("▶ Run F v2 argv:", " ".join(argv), flush=True)
    sys.argv = ["skill_evolver_math_f.py"] + argv
    F.main()

    # 结束时导出可视化 + 记录 last global
    et.export_mermaid(os.path.join(args.tree_root, "evolution_tree.mmd"))


if __name__ == "__main__":
    main()
