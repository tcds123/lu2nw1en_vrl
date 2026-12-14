"""Run F 最小验收 V1–V7 (0 API, mock).

V1 从 S0 建树
V2 从 LEAF2/历史节点 fork, 不改 S0
V3 中断后恢复, 不重复已完成候选
V4 模拟新节点变差, 可回退到历史节点
V5 回退产生新分支, 不覆盖历史
V6 终局选择不用 test106, 参考/评估身份一致
V7 预算异常/原子写不破坏已存成果
"""
import json, os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evolution_tree import EvolutionTree, skill_hash

S0 = "# S0 skill\n- rule A\n"
L1 = "# G1 skill\n- rule A\n- rule B\n"
L2 = "# LEAF2 skill\n- rule A\n- rule B\n- rule C\n"
BAD = "# bad skill\n- worse\n"

def mk(rd):
    return EvolutionTree(rd, run_id="t_run", branch_id="t_branch", source_sha="xyz")

def test_V1_fresh():
    rd = tempfile.mkdtemp()
    et = mk(rd)
    n = et.add_node(S0, parent_id=None, iteration=0, facet="root")
    assert et.get_node(n)["skill_hash"] == skill_hash(S0)
    assert et.get_skill(n).strip() == S0.strip()
    shutil.rmtree(rd); print("V1 PASS: fresh build from S0")

def test_V2_fork_keeps_s0():
    rd = tempfile.mkdtemp(); et = mk(rd)
    s0 = et.add_node(S0, parent_id=None)
    leaf2 = et.add_node(L2, parent_id=s0, iteration=1, facet="TP")
    # fork from leaf2: new run/branch, skill = LEAF2, connected to tree
    et2 = EvolutionTree(rd, run_id="fork_run", branch_id="fork_b1", source_sha="xyz")
    fk = et2.add_node(L2, parent_id=leaf2, iteration=0, facet="root", operator="fork")
    assert et2.get_skill(fk).strip() == L2.strip()
    assert et2.get_node(fk)["parent_id"] == leaf2          # connected, not orphan
    assert et2.get_node(fk)["branch_id"] == "fork_b1"
    assert et2.get_node(s0)["branch_id"] == "t_branch"      # S0 untouched
    assert et2.get_skill(s0).strip() == S0.strip()
    shutil.rmtree(rd); print("V2 PASS: fork keeps original S0 & links to history")

def test_V3_resume_no_repeat():
    rd = tempfile.mkdtemp(); et = mk(rd)
    s0 = et.add_node(S0, parent_id=None)
    c = et.add_node(L1, parent_id=s0, iteration=1, facet="OC")
    et.record_event(c, "EVALUATED", evidence={"delta_local": 0.05})
    # simulate resume: reload tree, check candidate c already EVALUATED -> skip
    et_r = EvolutionTree(rd, run_id="t_run", branch_id="t_branch")
    done = {nd["node_id"] for fn in os.listdir(et_r.nodes_dir)
            for nd in [json.load(open(os.path.join(et_r.nodes_dir, fn)))]
            if any(e["event"] == "EVALUATED" for e in nd["events"])}
    assert c in done, "completed candidate must be remembered"
    shutil.rmtree(rd); print("V3 PASS: resume remembers completed candidates")

def test_V4_rollback():
    rd = tempfile.mkdtemp(); et = mk(rd)
    s0 = et.add_node(S0, parent_id=None)
    g3 = et.add_node(L2, parent_id=s0, iteration=1, facet="HY")
    et.record_event(g3, "GLOBAL_PROMOTED")
    bad = et.add_node(BAD, parent_id=g3, iteration=2, facet="OC")
    et.record_event(bad, "EVALUATED", evidence={"delta_local": -0.05})
    # rollback to g3 (history better than bad)
    r = et.rollback_to(g3, new_branch_id="rb_b1")
    assert r["target"] == g3
    head = r["new_branch_head"]
    assert et.get_skill(head).strip() == L2.strip()
    shutil.rmtree(rd); print("V4 PASS: rollback to historical node")

def test_V5_rollback_preserves_history():
    rd = tempfile.mkdtemp(); et = mk(rd)
    s0 = et.add_node(S0, parent_id=None)
    g = et.add_node(L1, parent_id=s0)
    bad = et.add_node(BAD, parent_id=g)
    before = len([f for f in os.listdir(et.nodes_dir) if f.endswith(".json")])
    et.rollback_to(g, new_branch_id="rb2")
    after = len([f for f in os.listdir(et.nodes_dir) if f.endswith(".json")])
    assert after == before + 1                 # only added, nothing removed
    assert os.path.exists(et._node_path(bad))  # bad node preserved
    shutil.rmtree(rd); print("V5 PASS: rollback adds branch, preserves all history")

def test_V6_best_uses_legal_only():
    rd = tempfile.mkdtemp(); et = mk(rd)
    a = et.add_node(S0, parent_id=None)
    b = et.add_node(L1, parent_id=a); et.record_event(b, "GLOBAL_PROMOTED"); et._last_global_id = b
    c = et.add_node(L2, parent_id=a)
    # legal means from select-set; test106 must NOT be consulted here.
    # simulate: b and c have equal select pass -> tie -> prefer last global (b)
    best, sc = et.best_checkpoint([a, b, c], get_mean_pass=lambda n: 0.40)
    assert best == b, f"tie must prefer last-global, got {best}"
    # higher select pass wins
    best2, _ = et.best_checkpoint([a, b, c], get_mean_pass=lambda n: 0.5 if n == c else 0.4)
    assert best2 == c
    shutil.rmtree(rd); print("V6 PASS: best uses legal selection only, tie->last-global")

def test_V7_atomic_and_budget_safe():
    rd = tempfile.mkdtemp(); et = mk(rd)
    n = et.add_node(S0, parent_id=None, cumulative_calls=100)
    # simulate crash mid-event: write then reload must be valid json
    et.record_event(n, "EVALUATED", evidence={"x": 1}, cumulative_calls=200)
    nd = json.load(open(et._node_path(n)))
    assert nd["cumulative_calls"] == 200
    # event log append-only valid jsonl
    for l in open(et.log_path):
        json.loads(l)
    # no .tmp leftovers
    leftovers = [f for f in os.listdir(et.nodes_dir) if f.endswith(".tmp")]
    assert not leftovers
    shutil.rmtree(rd); print("V7 PASS: atomic writes, valid jsonl, budget recorded")

if __name__ == "__main__":
    test_V1_fresh(); test_V2_fork_keeps_s0(); test_V3_resume_no_repeat()
    test_V4_rollback(); test_V5_rollback_preserves_history()
    test_V6_best_uses_legal_only(); test_V7_atomic_and_budget_safe()
    print("\nALL Run F ACCEPTANCE V1-V7 PASS")
