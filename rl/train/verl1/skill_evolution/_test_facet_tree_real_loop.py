#!/usr/bin/env python3
"""真实主循环回归夹具 (B7–B11 Step 1, 零 API).

驱动真实入口 `_run_facet_tree` (不经 helper), 只替换两个外部边界:
  - LLM 生成: mock ev.chat_target → 依据 system 中的轴名与父叶 id 选 action 序列, 对父叶施加
    深层改动 (facet_edit 仍过真实 facet_edit_guard; expand 仍过真实 section_expansion_guard).
  - 模型评测: mock tf.run_one → 按 skill md5 查 pass 表.

真实执行: eval_on / eval_paired、bootstrap_ci_lower、LOST guard、KEEP-PARENT、叶晋升、
全局晋升 (TREE-BEST / OVERLAY / EXPAND / PRUNE) 与 log 记录.

Skill 文本标记 (确定性; 见 _apply_actions):
  Option Comparison 段 " [<leaf>]"     叶身份 (初始叶 = "__init__")
  Hypotheses 段 " Step <r>."           该 Skill 的读数标签

Scenario:
  axis_leaf:  {axis: leaf_text}   该轴初始叶 (缺省 _mk_slots())
  actions:    {(leaf_id, axis): [seq, ...]}  依次取下一个 seq (耗尽重复最后一个)
              seq: ("leaf", id) | ("g", s, v) | ("step", v) | ("addsec", name, s, v)
  stats:      {leaf_id: [(global_step, value)]}  该叶读数随全局推进步变化
  spec:       {(axis, seq_idx[, "g"]): (kind, r1, r2)}
              kind: "h"  读数 = 表中档位 r (值 ∈ [-2,-1,0,+1,+2])
                    "lt" 读数 = r1 档位, 但必须低于 reference (fail)
  stage1_actions: {(leaf_id, axis): [seq, ...]}  阶段 1 (推进真实状态用) 的候选动作

pass 表 (每批开始锁定 references):
  L[ax] = 各轴当前叶读数;  G = 当前全局步 G 读数.
  叶候选 (eval vs L): cand 读数 V → 表值 = V 若 V >= L 否则 L-ε
  全局候选 (eval vs G): cand 读数 V → 表值 = V 若 V >= G 否则 G-ε
  overlay 候选: 同全局候选, 由 (overlay, seq_idx) 指定.

调用示例见同目录 _cases_facet_tree_real_loop.py 与运行输出.
"""
import os
import re
import sys
import types
import json
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import tf_global_v2_math as tf
import skill_evolver_math as ev

_TITLE = "# Live Mathematical MCQ Heuristics\n"
_SECS = ["Option Comparison", "Theorem-Level Precision", "Hypotheses", "Final Answer"]
_SEC_BODY = {
    "Option Comparison": "- Compare each option against the theorem statement step by step and drop options with a mismatched hypothesis.",
    "Theorem-Level Precision": "- Check every hypothesis of the theorem and reject options that need extra assumptions.",
    "Hypotheses": "- Verify the hypotheses and domain carefully; distractors keep the theorem shape but alter assumptions.",
    "Final Answer": "- State the selected option label as the final answer.",
}
QIDS = ["q0", "q1", "q2"]
LEVELS = [-2, -1, 0, 1, 2]
S0V = 0.5
EPS = 0.1


def _mk_slots():
    return {k: "\n" + _SEC_BODY[k] + "\n" for k in _SECS}


def _compose(slots):
    return ev.facet_compose(_TITLE, slots)


def _key(s):
    return ev.md5(s)


def _leaf_of(skill):
    _, sl = ev.facet_decompose(skill)
    b = sl.get("Option Comparison", "")
    return b.split("[", 1)[1].split("]", 1)[0].strip() if "[" in b else "__init__"


def _set_leaf(sl, lid):
    ob = sl["Option Comparison"].split("[")[0].split(" [G")[0].rstrip("\n")
    sl["Option Comparison"] = ob + f" [{lid}]\n"


def _set_hyp(sl, v, tag=None):
    hb = sl["Hypotheses"].split(" Step")[0].split(" [g")[0].rstrip("\n")
    if v is not None:
        hb += f" Step {v}."
    if tag is not None:
        hb += f" [g{tag}]"
    sl["Hypotheses"] = hb + "\n"


def _apply_actions(sl_src, seq):
    sl = {k: sl_src.get(k, _mk_slots()[k]) for k in _SECS}
    for act in seq:
        k = act[0]
        if k == "leaf":
            _set_leaf(sl, act[1])
        elif k == "g":
            _set_leaf(sl, f"G{act[1]}")
            _set_hyp(sl, act[2], tag=act[1])
        elif k == "step":
            _set_hyp(sl, act[1], tag="aggr")
        elif k == "__prefix__":
            sl[act[1]] = "\n" + act[2] + "\n"
        elif k == "oc":
            old, new = act[1], act[2]
            assert len(old) == len(new), "oc 替换必须等长 (guard 只对长度变化做 md5 检查)"
            ob = sl["Option Comparison"]
            assert old in ob, f"oc 标记 {old!r} 不在 Option Comparison 段"
            sl["Option Comparison"] = ob.replace(old, new, 1)
        elif k == "addsec":
            sl[act[1]] = "\n- New targeted decision procedure for the uncovered failure type.\n"
            if len(act) > 4 and act[4]:
                sl[act[1]] += f" Note {act[4]}.\n"
            _set_hyp(sl, act[3], tag="aggr")
    return sl


def _items():
    return [{"id": q, "question": f"Question {q}", "choices":
             [{"label": "A", "text": "Option A"}, {"label": "B", "text": "Option B"}],
             "correct_choice": {"label": "A"}, "answer": "A"} for q in QIDS]


# ---------------------------------------------------------------------------
class Scenario:
    def __init__(self, actions=None, stats=None, spec=None, axis_leaf=None,
                 stage1_actions=None, iters=2, name="scn", **over):
        self.actions = actions or {}
        self.stats = stats or {}
        self.spec = spec or {}
        self.axis_leaf = axis_leaf or {}
        self.stage1_actions = stage1_actions or {}
        self.iters = iters
        self.name = name
        self.args_over = over


# ---------------------------------------------------------------------------
# mock LLM
# ---------------------------------------------------------------------------
_LLM = {"scn": None, "acks": {}, "phase": 1}


def _skill_from_system(system):
    if "## Task Format" in system:
        return system.split("## Skill", 1)[1].split("## Task Format", 1)[0].strip()
    return system  # 某些路径直接传 skill 文本


def _mock_chat_target(system="", user="", max_completion_tokens=4096, retries=2,
                      stage="", timeout=300, reasoning_effort=None, **kw):
    scn = _LLM["scn"]
    if stage == "evolver_expand":
        if getattr(scn, "phase", 1) != 2:
            raise RuntimeError("stage-1 does not drive expand")
        lst = scn.actions.get("__expand__", [[("addsec", SC_EXPAND_SEC, "aggr", "0")]])
        n = _LLM["acks"].get("__ex__", 0)
        _LLM["acks"]["__ex__"] = n + 1
        act = lst[min(n, len(lst) - 1)][0]
        return (f"## {act[1]}\n\n- New targeted decision procedure.\n Note {act[4]}.\n"
                if len(act) > 4 and act[4] else f"## {act[1]}\n\n- New targeted decision procedure.\n"), None
    fm = re.search(r"Only edit the section named `(.+?)`", user)
    if not fm:
        return user, None   # facet_edit_guard 式调用: 原样返回
    ax = fm.group(1)
    lid = _LLM.get("cur_lid") or "__init__"
    src = (scn.actions if scn.phase == 2 else scn.actions)
    lst = src.get((lid, ax))
    if not lst:
        return _parent_section(ax), None
    n = _LLM["acks"].get((lid, ax), 0)
    seq = lst[min(n, len(lst) - 1)]
    _LLM["acks"][(lid, ax)] = n + 1
    sk = _reconstruct(None, seq)
    if _LLM.get("on_output"):
        _LLM["on_output"](sk)
    return _section_text(sk, ax), None


def _section_text(skill, ax):
    return skill.split("## " + ax, 1)[1].split("\n## ", 1)[0]


def _parent_section(ax):
    return _section_text(_compose(_mk_slots()), ax)


def _section_in_place(ax, parent_body, child_full):
    parent_body = parent_body.strip("\n")
    """新段正文 = 父段正文原地替换为新段 (保证与父段等长, facet_edit_guard 的原地替换语义)."""
    child_body = child_full.split("## " + ax, 1)[1].split("\n## ", 1)[0]
    pb, cb = parent_body.strip("\n"), child_body.strip("\n")
    if len(pb) != len(cb):
        return _strip_prefix(child_body)
    out = []
    i = 0
    for a, b in zip(pb, cb):
        if a != b:
            out.append(b)
            i += 1
        else:
            out.append(a)
    return "".join(out) if i else _strip_prefix(child_body)


def _prefix_from_section(ax, body):
    """父候选的正式行 (保留到第一个行动作标记之前): 去掉 " Step…"/" [g…]"/" [leaf]" 等标记与深改行."""
    lines = [ln for ln in body.split("\n") if ln.strip()]
    base_lines = [ln for ln in lines if not re.search(r" (Step|Note) |Step \d+\.", ln)]
    return "\n".join(base_lines)


def _strip_prefix(txt):
    t = txt.lstrip("\n")
    if t and not t.endswith("\n"):
        t += "\n"
    return "\n" + t


SC_EXPAND_SEC = "New Targeted Procedure"


# ---------------------------------------------------------------------------
class TableMiss(KeyError):
    def __init__(self, digest, skill):
        super().__init__(digest)
        self.digest = digest
        self.skill = skill


class PassTable:
    def __init__(self):
        self.t = {}
        self.calls = []

    def set(self, skill, vals):
        self.t[_key(skill)] = {q: float(v) for q, v in zip(QIDS, vals)}

    def register(self, skill):
        h = _key(skill)
        if h not in self.t:
            self.t[h] = {q: S0V for q in QIDS}

    def tbl_miss(self, h):
        return TableMiss(h, self.last_skill)

    def missing(self, h):
        return h

    def __call__(self, it, skill, stage="tf_v2_b", k=1, retries=2, capture_cb=None, **kw):
        qid = str(it["id"])
        h = _key(skill)
        self.last_skill = skill
        self.calls.append((stage, h))
        if h not in self.t:
            if stage == "evolver_diag":   # 诊断读取 (collect_failures) 不参与晋升检查 → 直通 S0 读数
                pr = S0V
            else:
                raise self.tbl_miss(h)
        else:
            pr = self.t[h][qid]
        return {"id": qid, "pass_rate": pr, "n_pass": round(pr * k),
                "n_samples": k, "n_error": 0, "abandoned": False,
                "response": "", "predicted_label": "", "correct_label": ""}


# ---------------------------------------------------------------------------
class Observe:
    def __init__(self, scn):
        self.scn = scn
        self.round_bump = 0
        self.t = 0
        self.leaf_state = {}
        self.g_lid = None
        self._i = {}
        self.batches = []      # [{t, ax, leaf, uid}]  (记录本批候选 reference 身份)
        self.overlay_specs = []

    def install(self):
        self.batches = []   # 每轮只记录本轮批次
        self._o = (ev.facet_edit_guard, ev._overlay_assemble)
        ev.facet_edit_guard = self._guard
        ev._overlay_assemble = self._overlay

    def uninstall(self):
        ev.facet_edit_guard, ev._overlay_assemble = self._o

    def init(self, g_lid):
        for ax in _SECS:
            self.leaf_state[ax] = self.scn.axis_leaf.get(ax) or _compose(_mk_slots())
        self.g_lid = g_lid

    def _guard(self, parent_slots, target_key, child_text):
        _LLM["cur_lid"] = _leaf_of(_compose(parent_slots))
        pskill = _compose(parent_slots)
        ptxt = pskill
        m = re.search(r"## " + re.escape(target_key) + r"\n(.*?)(?=\n## |\Z)", pskill, re.S)
        self.cur_parent_section = m.group(1) if m else None
        new_slots, ok = self._o[0](parent_slots, target_key, child_text)
        if not ok:
            return new_slots, ok
        pk = _key(_compose(parent_slots))
        i = self._i.get((target_key, pk), 0)
        self._i[(target_key, pk)] = i + 1
        self.batches.append({"t": self.t, "ax": target_key, "parent_key": pk,
                             "leaf": _leaf_of(_compose(parent_slots)), "uid": i,
                             "child": _compose(new_slots)})
        return new_slots, ok

    def _overlay(self, title, root_slots, best_node_slots, donors, freeze):
        res = self._o[1](title, root_slots, best_node_slots, donors, freeze)
        if res[3]:
            self.overlay_specs.append((self.t, res[1]))
        return res

    def leaf_val(self, ax, g_step):
        lid = _leaf_of(self.leaf_state[ax])
        pts = self.scn.stats.get(lid)
        if not pts:
            return 0.5
        cur = [v for gs, v in pts if gs <= g_step]
        return cur[-1] if cur else pts[0][1]

    def g_val(self, g_step):
        pts = self.scn.stats.get(self.g_lid) if self.g_lid else None
        cur = [v for gs, v in pts if gs <= g_step] if pts else []
        return cur[-1] if cur else 0.5


def _lvl(r):
    return S0V + EPS * r


def _reconstruct(section_body, seq):
    """以骨架 (S0 各段, 标记唯一) 为底, 施加 seq → 完整 skill 文本."""
    return _compose(_apply_actions(_mk_slots(), seq))


def build_table(scn, obs, g_step, pass_table):
    """构造本 iter 的 pass 表. 叶 reference = 本 iter 起始各轴叶读数; 全局 = 本 iter 起始 G 读数."""
    pass_table.t.clear()
    Lmap = {ax: obs.leaf_val(ax, g_step) for ax in _SECS}
    G = obs.g_val(g_step)
    for (lid, ax), lst in scn.actions.items():
        if lid == "__expand__" or ax == "__axis__":
            continue
        leaf_txt = obs.leaf_state.get(ax)
        if leaf_txt is None:
            continue
        if lid != "__init__" and _leaf_of(leaf_txt) != lid:
            continue
        ax_body = leaf_txt
        L = Lmap[ax]
        for si, seq in enumerate(lst):
            child = _reconstruct(None, seq)
            V = _cand_val(scn.spec.get((ax, si), ("h", 0, None)), L)
            pass_table.set(child, [max(V, L - EPS)] * len(QIDS))
            gspec = scn.spec.get((ax, si, "g"))
            if gspec is not None:
                W = _cand_val(gspec, G)
                pass_table.set(child, [max(W, G - EPS)] * len(QIDS))
    for t, txt in obs.overlay_specs:
        spec = scn.spec.get("overlay", ("lt", -1, None))
        V = _cand_val(spec, G)
        pass_table.set(txt, [max(V, G - EPS)] * len(QIDS))
    return Lmap, G


def _cand_val(spec, ref):
    kind = spec[0]
    if kind == "h":
        return _lvl(spec[1])
    if kind == "lt":
        return min(_lvl(spec[1]), ref - EPS)
    raise ValueError(f"bad spec {spec}")


# ---------------------------------------------------------------------------
def make_args(**over):
    ns = types.SimpleNamespace()
    d = dict(
        facet_axes=", ".join(_SECS), freeze_facet="Final Answer",
        bootstrap=False, crossover=False, overlay=False, expand=False,
        expand_every=2, expand_candidates=1, strengthen=False, strengthen_per_type=False,
        merge_prune=False, global_inherit=False, pop_mutation=False, pop_eps=0.3,
        paired_rescore=False, n_parallel=1, parallel_diversity="auto",
        pool_filter=False, pool_eps=0.02, select_lcb=False, subset_admit=False,
        facet_group_admit=False, donor_topk=1,
        iters=2, K=1, eval_k=1, n_diag=8, probe_seed=7, resume=False,
        emergent_facets=False, dynamic_registry=False,
        xo_multiparent=0, xo_donor_directed=False, xo_allow_merge=False,
        xo_cohere_retries=0, xo_pair_retries=0, allow_merge=False,
        max_calls=0, wall_seconds=0, out_dir=None, run_id="t",
        s0_cache="", init_skill="", s0="", split_dir="", shuffle_seed=0,
        model="", temperature=0.0,
        no_emergence=True, held_out_gate=False, held_out_k=1, held_out_ci_gate=0.0,
        held_out_split_dir="", probe_split="val", probe_ratio=1.0,
        coverage_diagnosis=False, structure_evolution=False, learn_positive=False,
        train_n=0, ablate_antideg=False, ablate_failure=False, ablate_gepa=False,
        ablate_consolidate=False, fix_exploration=True, allow_modify=False,
        select_exclude_train=False, select_by_ci=False, patience=0,
        gate_consolidate=False, facet_tree=True, data_driven_focus=False,
        cache_failures=False, self_test_facet=False, meta_contrast=False,
        consolidate_every=0, struct_temp=0.0,
    )
    d.update(over)
    for k, v in d.items():
        setattr(ns, k, v)
    return ns


def _iters(args, t):
    ns = types.SimpleNamespace(**vars(args))
    ns.iters = t
    return ns


def run_real_loop(scn, phase=1):
    """真实驱动 _run_facet_tree (逐 iter 独立调用). 返回 RunResult."""
    scn.phase = phase
    args = make_args(iters=scn.iters, **scn.args_over)
    out_dir = tempfile.mkdtemp(prefix=f"fx_{scn.name}_")
    init = scn.args_over.pop("init_skill", None) or _compose(_mk_slots())
    s0_cache = {q: {"pass_rate": S0V} for q in QIDS}
    obs = Observe(scn)
    g_lid = scn.args_over.get("g_lid", None)
    obs.init(g_lid)
    orig = (ev.chat_target, tf.run_one)
    pass_table = PassTable()
    globals().setdefault("_ENV", {})["table"] = pass_table
    ev.chat_target = _mock_chat_target
    tf.run_one = pass_table
    ev.run_one = pass_table
    _LLM["scn"] = scn
    _LLM["phase"] = phase
    _LLM["on_output"] = lambda child_skill: _register(pass_table, scn, obs, g_step_of(t), child_skill)
    recs = []
    try:
        for t in range(1, scn.iters + 1):
            obs.t = t
            _LLM["acks"] = {}
            g_step = scn.__dict__.setdefault("_gstep", {}).get(t, t - 1)
            for _ in range(4):
                _LLM["acks"] = {}
                Lmap, G = build_table(scn, obs, g_step, pass_table)
                _LLM["g_step"] = g_step
                rdir = os.path.join(out_dir, f"r{obs.round_bump}_t{t}")
                os.makedirs(rdir, exist_ok=True)
                globals().setdefault("_ENV", {}).setdefault("rounds", 0)
                _ENV["rounds"] = _ENV.get("rounds", 0) + 1
                obs.install()
                try:
                    sk, d, ci = ev._run_facet_tree(
                        _iters(args, t), init, s0_cache, _items(), _items(),
                        S0V, 0.0 if g_lid == "__init__" else 0.0, 0.0, rdir, {"iters": []})
                except TableMiss as _e:
                    # 候选的 reference 是较新的叶 → 回读真实结果, 重建表重试
                    obs.uninstall()
                    _absorb_soft(out_dir, t, obs)
                    # 仍缺 (如恒等 skill 被按父评估): 只为本轮直通登记, 不进晋升逻辑的决策依据
                    pass_table.set(_e.skill, [S0V] * len(QIDS)) if _e.skill else None
                    _LLM["acks"] = {}
                    continue
                obs.uninstall()
                lg = json.load(open(os.path.join(rdir, "evolver_log.json")))
                recs.append({"t": t, "best_skill": sk, "best_delta": d, "best_ci": ci,
                             "log": lg["iters"][-1], "batches": list(obs.batches),
                             "Lmap": Lmap, "G": G, "pass_table": dict(pass_table.t)})
                _absorb(out_dir, t, obs)
                break
            else:
                raise RuntimeError(f"iter {t}: table did not converge")
    finally:
        obs.uninstall()
        ev.chat_target, tf.run_one = orig
        ev.run_one = orig[1]
    globals().setdefault("_ENV", {})["out"] = [(r["t"], r["best_skill"]) for r in recs]
    rr = RunResult(recs)
    rr.out_dir = out_dir
    return rr


def g_step_of(t):
    return t - 1


_REG = {}


def _register(pass_table, scn, obs, g_step, child_skill):
    """LLM 产出新候选时登记其表值 (叶 reference = 本 iter 起始叶; 全局 = 本 iter 起始 G)."""
    pass_table.register(child_skill)


def _absorb(out_dir, t, obs):
    """回读本轮真实结果: 按 round 分组, 取各轴在最佳轮产物 (round≥1 如有) 中的 skill."""
    for rnd in (1, 0):
        p = os.path.join(out_dir, f"tree_iter{t}_r{rnd}.json")
        if os.path.exists(p):
            for nd in json.load(open(p)):
                obs.leaf_state[nd["facet"]] = nd["skill"]
            if rnd == 1:
                obs.round_bump += 1
            return


def _absorb_soft(out_dir, t, obs):
    p = os.path.join(out_dir, f"r{obs.round_bump}_t{t}", f"tree_iter{t}.json")
    if os.path.exists(p):
        _absorb(out_dir, t, obs)


def _infer_gstep(obs):
    return obs.t - 1


class RunResult:
    def __init__(self, recs):
        self.recs = recs
        self.best_skill = recs[-1]["best_skill"]
        self.best_delta = recs[-1]["best_delta"]

    def rec(self, t):
        return self.recs[t - 1]
