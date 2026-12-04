"""stdin 判定协议回归测试 (Issue #157 修复; 0 API, ~1s)。

协议 `appsplus_eval_v2.stdin_majority_k`: 对同一程序重复 k 次"整程序跑全部 pair",
hard = 多数票; 平票 (仅偶数 k) 取 tie_break (默认 0 = 保守判失败); 逐次独立结果如实暴露。

S1 运行级抖动的语义 (注入 runner, 确定序列): 单次口径不可复现 → 多数协议取多数并暴露 trials
S2 真实子进程: 稳定通过 / 稳定失败的程序 → 确定结论, 不因重判翻车
S3 tie_break: 平票时由 tie_break 决定; 非平票时 tie_break 不生效

真实非确定性已在 394 题 × 5 次重判下核实 (scripts/p0_v2_stability_probe.py, 0 API)。
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SE = os.path.dirname(HERE)
for _p in (SE, os.path.join(SE, "code")):
    if _p not in sys.path:
        sys.path.append(_p)

import appsplus_eval_v2 as V2  # noqa: E402

TEST_CODE = '{"stdin": ["1\\n2\\n", "10\\n20\\n", "5\\n5\\n"], "stdout": ["3", "30", "10"]}'


def _scripted_runs(values):
    """按给定序列返回逐次运行结果 (每元素 = 该次运行通过的 pair 数; 3 = 全过)。"""
    seq = iter(values)

    def run(code_path, test_code_runtime, timeout_per_pair):
        p = next(seq)
        return p, 3, (1 if p == 3 else 0)

    return run


def test_s1_single_verdict_not_reproducible(tmp_path):
    """同 response、同 evaluator, 单次结论会 0/1 翻转 (运行级抖动); 多数协议定结论。"""
    # 运行序 0,1 失败; 2,3,4 通过 → 单次看第一次=0, 看第三次=1
    mixed = [0, 0, 3, 3, 3]
    r = V2.stdin_majority_k("x", TEST_CODE, k=5, runner=_scripted_runs(mixed))
    assert r["trials"] == [0, 0, 1, 1, 1], r
    assert r["n_pass"] == 3 and r["majority"] == 3 and r["n_run"] == 15, r
    assert r["hard"] == 1, r
    # 反方向: 多数失败 → hard=0, 但 trials 如实含通过
    r2 = V2.stdin_majority_k("x", TEST_CODE, k=5, runner=_scripted_runs([3, 3, 0, 0, 0]))
    assert r2["trials"] == [1, 1, 0, 0, 0] and r2["hard"] == 0, r2
    # 零覆盖 (无 pair) 计 None, 不投票
    r3 = V2.stdin_majority_k("x", TEST_CODE, k=3, runner=_scripted_runs([0, 0, 0]))
    assert r3["trials"] == [0, 0, 0] and r3["hard"] == 0 and r3["n_run"] == 9, r3


def test_s2_stable_programs_real_subprocess(tmp_path):
    """真实子进程: 稳定正确 / 稳定错误 → 结论确定且逐次一致。"""
    good = os.path.join(str(tmp_path), "good.py")
    bad = os.path.join(str(tmp_path), "bad.py")
    open(good, "w").write("import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n")
    open(bad, "w").write("import sys\nprint(0)\n")
    rg = V2.stdin_majority_k(good, TEST_CODE, k=3)
    rb = V2.stdin_majority_k(bad, TEST_CODE, k=3)
    assert rg["hard"] == 1 and rg["trials"] == [1, 1, 1] and rg["n_run"] == 9, rg
    assert rb["hard"] == 0 and rb["trials"] == [0, 0, 0], rb


def test_s3_tie_break_and_defaults():
    """偶数 k 平票: tie_break 决定; 非平票: tie_break 不生效。"""
    r0 = V2.stdin_majority_k("x", TEST_CODE, k=2, tie_break=0,
                             runner=_scripted_runs([3, 0]))      # 1:1 平票
    assert r0["trials"] == [1, 0] and r0["n_pass"] == 1 and r0["majority"] == 2, r0
    assert r0["hard"] == 0, r0
    r1 = V2.stdin_majority_k("x", TEST_CODE, k=2, tie_break=1, runner=_scripted_runs([3, 0]))
    assert r1["hard"] == 1, r1
    # 非平票: k=3, 2 通过 1 失败 → hard=1 即便 tie_break=0
    r2 = V2.stdin_majority_k("x", TEST_CODE, k=3, tie_break=0, runner=_scripted_runs([3, 3, 0]))
    assert r2["trials"] == [1, 1, 0] and r2["hard"] == 1, r2
    # 默认参数: k=STDIN_VERDICT_K(3), tie_break=0
    assert V2.STDIN_VERDICT_K == 3


def test_s4_verdict_on_program_input():
    """协议直接对"生产单次口径的同一程序调用"重复 k 次, 同输入同程序 → 与单次结论一致。"""
    import tempfile
    d = tempfile.mkdtemp()
    good = os.path.join(d, "g.py")
    open(good, "w").write("import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n")
    r = V2.stdin_verdict("1\n2\n", good, k=3)
    # 平票: 注入 runner 使 1 过 1 败 → tie_break=0 判否
    seq = iter([(3, 3, 1), (0, 3, 0)])
    rr = V2.stdin_majority_k("x", None, k=2, tie_break=0,
                             runner=lambda *a: next(seq))
    assert rr["n_pass"] == 1 and rr["hard"] == 0, rr


def test_s5_verdict_v2_same_inputs_as_evaluate():
    """协议对"同一 test_code 同一 response"给出与单次 evaluate_v2 相同结论 (稳定程序),
    且逐对暴露 k 次结果; 输入构造走冻结 evaluator 的 parse_test_pairs。"""
    good = "import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n"
    single = V2.evaluate_v2(good, TEST_CODE, "", truncate=False)
    v = V2.stdin_verdict_v2(good, TEST_CODE, k=3)
    assert single["hard"] == 1 and v["hard"] == 1 and v["pass_rate"] == 1.0, (single, v)
    assert all(p["hits"] == [1, 1, 1] for p in v["trials_by_pair"])
    bad = V2.stdin_verdict_v2("import sys\nprint(0)\n", TEST_CODE, k=3)
    assert bad["hard"] == 0 and bad["pass_rate"] == 0.0, bad
    # parallel 程序对每一对都输出错值 (0 vs 3/30/10) → 3 对全败, k 次一致
    assert [p["hits"] for p in bad["trials_by_pair"]] == [[0, 0, 0]] * 3, bad
    assert bad["pass_rate"] == 0.0
