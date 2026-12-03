#!/usr/bin/env python3
"""真实主循环回归夹具 (B7–B11 Step 1, 零 API).

驱动真实入口 `_run_facet_tree`, 只替换两个外部边界:
  - LLM 生成: mock ev.chat_target → 在目标段追加唯一历史行 " [<tag>]" (facet_edit 仍过真实 guard).
    tag 由 (叶身份, 段名, 该叶该段的第几次编辑) 唯一决定 → 每个 candidate 文本确定.
  - 模型评测: mock tf.run_one → 按 (Skill hash, qid) 查预先固定成绩表; 未登记 → 报错.
真实执行: eval_on / eval_paired / bootstrap_ci_lower / LOST / KEEP-PARENT / 叶晋升 /
全局晋升 (TREE-BEST / OVERLAY / EXPAND / PRUNE) / log.

成绩由场景预先给出 (用户 2026-12-02 批准):
  scores: {tag: frozenset(qids 通过)}   tag = Skill 的"通过集合"标识 (见 SPEC).
  SPEC: 显式 Skill 规格, 如 {"init":(None,None), "OC:1":("OC",1), "OC:2":("OC",2)}
  tag_of_skill(skill) 从文本解析 tag → scores[tag].
同一 tag 在任何批次/角色下成绩相同; 未登记 tag → 直接报错 (不随机、不调整).

运行: 由 _cases_facet_tree_real_loop.py 驱动
"""
import os
import sys
import re
import json
import types
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import tf_global_v2_math as tf          # noqa: E402
import skill_evolver_math as ev         # noqa: E402

_TITLE = "# Live Mathematical MCQ Heuristics\n"
SECS = ["Option Comparison", "Theorem-Level Precision", "Hypotheses", "Final Answer"]
EVOLVABLE = SECS[:3]
_BODY = {
    "Option Comparison": "- Compare each option against the theorem statement step by step and drop options with a mismatched hypothesis.",
    "Theorem-Level Precision": "- Check every hypothesis of the theorem and reject options that need extra assumptions.",
    "Hypotheses": "- Verify the hypotheses and domain carefully.",
    "Final Answer": "- State the selected option label as the final answer.",
}
N_Q = 100
QIDS = [f"q{i}" for i in range(N_Q)]
_TAG_RE = re.compile(r" \[([A-Za-z]+:[0-9]+)\]")


def _mk_slots():
    return {k: "\n" + _BODY[k] + "\n" for k in SECS}


def _compose(slots):
    return ev.facet_compose(_TITLE, slots)


def _apply_actions(sl_src, seq):
    """addsec 追加段 (expand 用); 其余动作为空操作."""
    sl = {k: sl_src.get(k, _mk_slots()[k]) for k in SECS}
    for act in seq:
        if act[0] == "addsec":
            sl[act[1]] = "\n- New targeted decision procedure. [hEV:ddsec:0] \n\n"
    return sl


def _key(s):
    return ev.md5(s)


def tag_of_skill(skill):
    """Skill 文本 → tag. 每段取其最后一个 ' [<axis>:<n>]' 标记 (该段当前状态)."""
    _, sl = ev.facet_decompose(skill)
    out = []
    for ax in EVOLVABLE:
        ts = _TAG_RE.findall(sl.get(ax, ""))
        out.append(ts[-1] if ts else "-")
    for k in sl:
        if k not in SECS:
            out.append(k + ":" + ("y" if "[hEV" in sl[k] else "n"))
    return "|".join(out) if not out else "|".join(out)


_DIAG_KEYWORDS = ("iff", "unique", "regularit", "sharp", "restrict", "divisor")

def _items():
    # q0-q5 带可分类失败关键词 (仅当场景声明 diag_fail_qids 时在诊断读取中判失败)
    out = []
    for i, q in enumerate(QIDS):
        qt = f"Question {q}: prove if and only if the unique divisor cardinality."
        out.append({"id": q, "question": qt, "choices":
                    [{"label": "A", "text": "Option A"}, {"label": "B", "text": "Option B"}],
                    "correct_choice": {"label": "A"}, "answer": "A"})
    return out


class Scenario:
    """scores: {tag: 通过题集合 subset of QIDS}; ss: 返回每叶每段编辑次数上限? 不需要. """

    def __init__(self, scores, silent_axes=(), iters=1, name="scn", plan=None,
                 diag_fail_qids=(), **over):
        self.diag_fail_qids = diag_fail_qids
        self.plan = plan       # {"<axis>": {t: tag}} 指定 t 轮该轴候选的 tag (固定, 不随叶身份变)
        self.scores = scores
        self.silent_axes = set(silent_axes)
        self.iters = iters
        self.name = name
        self.args_over = over


_LLM = {"scn": None, "cur_lid": None, "cur_axis": None, "n": {}, "t": 1}
_REFLOG = []


def _tag_for(lid, ax, scn):
    """该叶该段的下一候选 tag. plan 指定时按 (轴, 当前 iter) 取固定 tag; 否则按叶内计数."""
    if scn.plan and ax in scn.plan and _LLM["t"] in scn.plan[ax]:
        return scn.plan[ax][_LLM["t"]]
    n = _LLM["n"].get((lid, ax), 0) + 1
    _LLM["n"][(lid, ax)] = n
    return f"{ax[:3]}:{n}"


def _mock_chat_target(system="", user="", max_completion_tokens=4096, retries=2,
                      stage="", timeout=300, reasoning_effort=None, **kw):
    scn = _LLM["scn"]
    if stage == "evolver_expand":
        nm = "EV-Expanded"
        full = _compose(_apply_actions(_mk_slots(), [("addsec", nm)]))
        if _LLM.get("on_output"):
            _LLM["on_output"](full)
        return "## " + nm + "\n\n- New targeted decision procedure. [hEV:ddsec:0] \n\n", None
    if "## ASSEMBLED SKILL" in user:
        # crossover coherence pass: 夹具回显组装后的 skill (合法最小 coherence = 不改动)
        m = re.search(r"## ASSEMBLED SKILL.*?\n(.*)$", user, re.S)
        return (m.group(1).strip() if m else user), None
    fm = re.search(r"Only edit the section named `(.+?)`", user)
    if not fm:
        return user, None
    ax = fm.group(1)
    if ax in scn.silent_axes:
        return re.search(r"## CURRENT SECTION `" + re.escape(ax) + r"`\n(.*?)## DIAGNOSTIC FAILURES",
                         user, re.S).group(1), None
    lid = _LLM.get("cur_lid") or "init"
    tag = _tag_for(lid, ax, scn)
    sm = re.search(r"## CURRENT SECTION `" + re.escape(ax) + r"`\n(.*?)## DIAGNOSTIC FAILURES", user, re.S)
    body = (sm.group(1) if sm else _BODY[ax]).rstrip("\n")
    return body + f"\n- Targeted decision step [{tag}]\n\n", None


class PassTable:
    def __init__(self, scn):
        self.scn = scn
        self.t = {}
        self.calls = []
        self.diag_qids = set(getattr(scn, "diag_fail_qids", ()) or ())

    def score(self, skill):
        tag = tag_of_skill(skill)
        if tag not in self.scn.scores:
            raise KeyError(f"UNSCORED skill tag={tag!r}")
        passing = self.scn.scores[tag]
        return tag, passing

    def __call__(self, it, skill, stage="tf_v2_b", k=1, retries=2, capture_cb=None, **kw):
        qid = str(it["id"])
        if stage == "evolver_diag" and qid in self.diag_qids:
            # 诊断专用: 这些题在诊断读取时固定判失败 (仅触发失败类型发现; 不用于任何晋升评估)
            return {"id": qid, "pass_rate": 0.0, "n_pass": 0, "n_samples": k,
                    "n_error": 0, "abandoned": False, "agent_ok": True, "response": "wrong",
                    "predicted_label": "B", "correct_label": "A",
                    "theorem_type": "?", "fail_reason": "em"}
        tag, passing = self.score(skill)
        pr = 1.0 if qid in passing else 0.0
        return {"id": qid, "pass_rate": pr, "n_pass": int(pr * k), "n_samples": k,
                "n_error": 0, "abandoned": False, "response": "",
                "predicted_label": "", "correct_label": ""}


def make_args(**over):
    ns = types.SimpleNamespace()
    d = dict(
        facet_axes=", ".join(SECS), freeze_facet="Final Answer",
        bootstrap=False, crossover=False, overlay=False, expand=False,
        expand_every=1, expand_candidates=1, strengthen=False, strengthen_per_type=False,
        merge_prune=False, global_inherit=False, pop_mutation=False, pop_eps=0.3,
        paired_rescore=False, n_parallel=1, parallel_diversity="auto",
        pool_filter=False, pool_eps=0.02, select_lcb=False, subset_admit=False,
        facet_group_admit=False, donor_topk=1,
        iters=1, K=1, eval_k=1, n_diag=8, probe_seed=7, resume=False,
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


class Observe:
    def __init__(self):
        self.t = 0
        self.batches = []

    def install(self):
        self.batches = []
        self._o = ev.facet_edit_guard
        ev.facet_edit_guard = self._guard

    def uninstall(self):
        if hasattr(self, "_o"):
            ev.facet_edit_guard = self._o
            del self._o

    def _guard(self, parent_slots, target_key, child_text):
        _LLM["cur_lid"] = tag_of_skill(_compose(parent_slots))
        ns, ok = self._o(parent_slots, target_key, child_text)
        if ok:
            self.batches.append({"t": self.t, "ax": target_key,
                                 "parent": _LLM["cur_lid"], "child": tag_of_skill(_compose(ns))})
        return ns, ok


def run_real_loop(scn):
    """每 iter 独立真实调用 _run_facet_tree (iters=1..N 连续语义)."""
    args = make_args(iters=1, **scn.args_over)
    out_dir = tempfile.mkdtemp(prefix=f"fx_{scn.name}_")
    init = _compose(_mk_slots())
    init_tag = tag_of_skill(init)
    s0_cache = {q: {"pass_rate": 1.0 if q in scn.scores[init_tag] else 0.0} for q in QIDS}
    obs = Observe()
    pass_table = PassTable(scn)
    orig = (ev.chat_target, tf.run_one, tf.eval_on, tf.eval_paired)
    ev.chat_target = _mock_chat_target
    tf.run_one = pass_table
    ev.run_one = pass_table
    # 评测入口透明记录: 实际 comparison 的 (候选, 实际 reference) — 断言"实际 evaluator reference"用.
    # 只是包一层记录, 不改变评估结果 (叶替换须用 vs-L、全局晋升须用 vs-G 的检查基于此).
    _REFLOG.clear()

    def _rec_eval_on(items, skill_content, s0_cache, **k):
        _REFLOG.append({"entry": "eval_on", "stage": k.get("stage"),
                        "cand": tag_of_skill(skill_content),
                        "ref": "S0" if not str(k.get("stage", "")).startswith("evolver_facet_ref") else "REF:" + str(k.get("stage")).split(":")[-1],
                        "cand_hash": _key(skill_content), "arg": tag_of_skill(skill_content)})
        return orig[2](items, skill_content, s0_cache, **k)

    def _rec_eval_paired(items, cand, base, **k):
        _REFLOG.append({"entry": "eval_paired", "stage": k.get("stage"),
                        "cand": tag_of_skill(cand), "ref": tag_of_skill(base),
                        "cand_hash": _key(cand), "ref_hash": _key(base)})
        return orig[3](items, cand, base, **k)

    # 注意: _run_facet_tree 经模块级名字调用 eval_on/eval_paired, 故 patch 模块属性.
    ev.eval_on = _rec_eval_on
    ev.eval_paired = _rec_eval_paired
    _LLM["scn"] = scn
    recs = []
    try:
        for t in range(1, scn.iters + 1):
            obs.t = t
            _LLM["t"] = t
            _LLM["n"] = {}
            obs.install()
            try:
                sk, d, ci = ev._run_facet_tree(_iters(args, t), init, s0_cache, _items(),
                                               _items(), 0.5, 0.0, 0.0, out_dir, {"iters": []})
            finally:
                obs.uninstall()
            recs.append({"t": t, "best_skill": sk, "best_delta": d, "best_ci": ci,
                         "tag": tag_of_skill(sk), "n_pass": len(scn.scores.get(tag_of_skill(sk), ())),
                         "batches": list(obs.batches)})
    finally:
        ev.chat_target, tf.run_one = orig[0], orig[1]
        ev.run_one = orig[1]          # ev.run_one 原本即绑定 tf.run_one 的模块级导入
        ev.eval_on, ev.eval_paired = orig[2], orig[3]
        _LLM["scn"] = None
    rr = RunResult(recs)
    rr.reflog = list(_REFLOG)
    rr.out_dir = out_dir
    return rr


def _iters(args, t):
    ns = types.SimpleNamespace(**vars(args))
    ns.iters = t
    return ns


class RunResult:
    def __init__(self, recs):
        self.recs = recs
        self.best_skill = recs[-1]["best_skill"]
        self.best_delta = recs[-1]["best_delta"]
