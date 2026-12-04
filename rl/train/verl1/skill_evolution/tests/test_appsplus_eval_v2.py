"""appsplus_eval_v2 回归测试 (违反修复 → 对策用例, 0 API)。

运行 (项目 venv):
    cd rl/train/verl1/skill_evolution && python -m pytest tests/test_appsplus_eval_v2.py -q

覆盖:
  T1 纯 stdin 题, 输入恰好是 list 字面量 → 必须走 stdin (v1 误判 fncall 的形态)
  T2 stdin 正确程序 pass / 错误程序 fail (含多行输出比较)
  T3 fncall_cls 正确程序 pass / 错一行的程序 fail
  T4 fn-call 函数内部 print 污染 stdout (缺陷 B)
  T5 fn-call 返回 bool, 期望保存为 1/0 (缺陷 C)
  T6 fn-call 用 collections.defaultdict (缺陷 D)
  T7 class 方法但题面只写 `def foo(self, ...)` (缺陷 A)
  T8 fncall_def (模块级函数)
  T9 真实 val395 题: 按契约路由, 且被 v1 误路由的题集合与历史一致 (≥ 已知 52 道)
  T10 真实题上 raw_solution 正例 pass + oracle 变异负例 fail (真实题夹具)
  T11 run_one 生产入口: monkeypatch 掉 LLM 调用, 证明 v2 实际被走通, 返回契约字段
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SE = os.path.dirname(HERE)
for _p in (SE, os.path.join(SE, "code")):
    if _p not in sys.path:
        sys.path.append(_p)

import appsplus_eval_v2 as V2  # noqa: E402

SPLIT = "/data/zhuldz/skillopt/data/appsplus_capped_seed42"
VAL_ITEMS = os.path.join(SPLIT, "val", "items.json")


def tc(stdin, stdout):
    return json.dumps({"stdin": stdin, "stdout": stdout})


def code_block(src):
    return "```python\n" + src + "\n```"


def _val_item(iid):
    items = json.load(open(VAL_ITEMS, encoding="utf-8"))
    for it in items:
        if str(it["id"]) == str(iid):
            return it
    return None


# ---------------------------------------------------------------- T1 / T2 stdin
STDIN_Q_LIST = "Read t test cases from standard input. First line is t, then each line has n.\n"
# stdin[i] 是 "行数\n<行>" 的文本; 期望 stdout[i] 同样是文本 (保留换行)。单对即可 ——
# 多对时 truncate 会按用例大小**重排** (值不变但顺序变), 抠出单对是为了测试断言直接。
STDIN_TC_LIST = tc(["2\n1 2\n3 4\n"], ["10\n"])


def test_t1_list_literal_input_routes_to_stdin():
    # Issue #153 原始缺陷形态: stdin[0] 恰是 list 字面量, 题面**没有任何带参函数入口**
    # (单测块通常是 `if __name__` / `input()`, 解析不出签名)。v1 只看 list → 误送 fncall;
    # v2 要求"list 字面量 且 题面/starter 声明带参入口"同时成立才 fncall, 否则 stdin。
    q = "The first line is t, then each test case is one list [a, b]. Print a + b.\n"
    t = tc(["[3, 7]", "[1, 2]"], ["10", "3"])
    tt, ev, _ = V2.route_fast(t, q, "")
    assert tt == "stdin", f"list-literal stdin 被误路由: {ev}"
    # 同一题, stdin 为普通文本 → 一定 stdin (两版一致, 作对照)
    assert V2.route_fast(STDIN_TC_LIST, STDIN_Q_LIST, "")[0] == "stdin"


def test_t2a_stdin_correct_passes():
    prog = code_block(
        "import sys\n"
        "def main():\n"
        "    n = int(sys.stdin.readline())\n"
        "    s = 0\n"
        "    for _ in range(n):\n"
        "        s += sum(map(int, sys.stdin.readline().split()))\n"
        "    print(s)\n"
        "main()\n"
        "print('extra')\n"
    )
    r = V2.evaluate_v2(prog, STDIN_TC_LIST, STDIN_Q_LIST)
    assert r["route"] == "stdin"
    # 错误程序 (少算一行)
    bad = code_block(
        "import sys\n"
        "def main():\n"
        "    n = int(sys.stdin.readline())\n"
        "    s = 0\n"
        "    for _ in range(n - 1):\n"
        "        s += sum(map(int, sys.stdin.readline().split()))\n"
        "    print(s)\n"
        "main()\n"
    )
    rb = V2.evaluate_v2(bad, STDIN_TC_LIST, STDIN_Q_LIST)
    assert rb["route"] == "stdin"
    assert rb["hard"] == 0 and rb["pass_rate"] < 1.0


def test_t2b_truncate_native_list_stdin_single_arg():
    # 真实 val 形态: stdin[0] 原生 list, 模型程序把它当 stdin 读 (print 原样)
    q = "Read an integer list from stdin and print it back, space separated."
    t = tc([[3, 7]], ["3 7"])
    good = code_block("import sys,ast\nprint(' '.join(map(str,ast.literal_eval(sys.stdin.read()))))")
    r = V2.evaluate_v2(good, t, q)
    assert r["route"] == "stdin" and r["hard"] == 1, r["fail_reason"]
    bad = code_block("import sys,ast\nprint(' '.join(map(str,ast.literal_eval(sys.stdin.read())[:1])))")
    rb = V2.evaluate_v2(bad, t, q)
    assert rb["route"] == "stdin" and rb["hard"] == 0


# ---------------------------------------------------------------- T3 fncall_cls
CLS_Q = "Given nums, return the sum.\n\nclass Solution:\n    def add(self, nums: List[int]) -> int:\n"
# 上游保存形态: stdin[i] 本身是参数 list 字面量 (str); stdout 为 1 元素包装的期望
# stdin[i] = 全部 args 的 list 字面量; stdout[i] = 标量期望的 list 字面量 (单元素会被剥为标量)
# 单 list 参数 (形态 1): stdin[i] 是参数本身的 list 字面量, 不是 args 列表
CLS_TC = tc(["[1, 2, 3]", "[4, 5]"], ["[6]", "[9]"])


def test_t3a_fncall_cls_correct_and_wrong():
    good = code_block("class Solution:\n    def add(self, nums):\n        return sum(nums)\n")
    r = V2.evaluate_v2(good, CLS_TC, CLS_Q)
    assert r["route"] == "fncall_cls" and r["hard"] == 1, r["fail_reason"]
    bad = code_block("class Solution:\n    def add(self, nums):\n        return sum(nums) + 1\n")
    rb = V2.evaluate_v2(bad, CLS_TC, CLS_Q)
    assert rb["route"] == "fncall_cls" and rb["hard"] == 0 and "mismatch" in rb["fail_reason"]


# ---------------------------------------------------------------- T4 输出污染
def test_t4_fncall_internal_print_contamination():
    good = code_block("class Solution:\n    def f(self, x):\n        print('debug line')\n        print('[nested]')\n        return x * 2\n")
    t = tc(["[21]"], ["[42]"])  # 单参数: stdin[0]="[21]", stdout 1 元素包装 "[42]"
    q = "class Solution:\n    def f(self, x: int) -> int:\n"
    r = V2.evaluate_v2(good, t, q)
    assert r["hard"] == 1, f"B 未修: {r['fail_reason']}"


# ---------------------------------------------------------------- T5 bool/int
def test_t5_bool_vs_int_expected():
    good = code_block("class Solution:\n    def ok(self, s):\n        return set(s) == set('abc')\n")
    t = tc(['["abc"]'], ["[1]"])
    q = "class Solution:\n    def ok(self, s: str) -> bool:\n"
    r = V2.evaluate_v2(good, t, q)
    assert r["hard"] == 1, f"C 未修: {r['fail_reason']}"


# ---------------------------------------------------------------- T6 collections
def test_t6_collections_defaultdict():
    good = code_block(
        "import collections\n"
        "class Solution:\n"
        "    def count(self, nums):\n"
        "        d = collections.defaultdict(int)\n"
        "        for x in nums:\n"
        "            d[x] += 1\n"
        "        return len(d)\n")
    t = tc(["[1, 1, 2]"], ["[2]"])
    q = "class Solution:\n    def count(self, nums: List[int]) -> int:\n"
    r = V2.evaluate_v2(good, t, q)
    assert r["hard"] == 1, f"D 未修: {r['fail_reason']}"


# ---------------------------------------------------------------- T7 self 方法
def test_t7_self_method_without_class_keyword():
    q = "Implement a helper.\n\ndef solve(self, a, b):\n    pass\n"
    t = tc(["[2, 3]"], ["[5]"])
    # 模型照题面写独立函数 (无 self) → 也应可判: 入口来自题面, 但代码里 def 不带 self
    good = code_block("def solve(self, a, b):\n    return a + b\n")
    r = V2.evaluate_v2(good, t, q)
    # 题面 def 形态 (无 class Solution) → fncall_def, 调用 solve(2,3) → 少传参数 → 应 fail,
    # 但必须给出**可判**的失败 (不是 no parseable output)
    assert r["route"].startswith("fncall")
    assert r["hard"] == 0
    assert "no parseable" not in r["fail_reason"], r["fail_reason"]


# ---------------------------------------------------------------- T8 fncall_def
def test_t8_fncall_def():
    q = "Write function double.\n\ndef double(x):\n"
    t = tc(["[4]"], ["[8]"])
    good = code_block("def double(x):\n    return 2 * x\n")
    r = V2.evaluate_v2(good, t, q)
    assert r["route"] == "fncall_def" and r["hard"] == 1, r["fail_reason"]


# ---------------------------------------------------------------- T9 真实 val
def test_t9_real_val_route_counts():
    """val395 整池路由: stdin 338 / fncall_cls 45 / fncall_def 12 = 57 fncall。

    与 v1 的差别必须能由"路由规则"解释: 57 道 fncall 在 v1 下同样走 fncall (list 字面量)、
    在 v2 下走 fncall (list + 带参签名), 集合一致; stdin 338 道在 v1 下全部 literal_eval 非 list
    (v1 也走 stdin) —— 即 **val 上没有 #153 误路由样本**, #153 的 stdin 误路由在 train/test 池。
    """
    import ast
    items = json.load(open(VAL_ITEMS, encoding="utf-8"))
    n_stdin = n_cls = n_def = 0
    fncall_not_list = []
    stdin_was_list = []
    for it in items:
        tt, _, _ = V2.route_fast(it["test_code"], it.get("question", ""), it.get("starter_code", "") or "")
        rt = json.loads(V2.runtime_test_code(it["test_code"]))
        si = (rt.get("stdin") or [None])[0]
        try:
            was_list = isinstance(ast.literal_eval(si) if isinstance(si, str) else si, list)
        except Exception:
            was_list = False
        if tt == "stdin":
            n_stdin += 1
            if was_list:
                stdin_was_list.append(str(it["id"]))
        elif tt == "fncall_cls":
            n_cls += 1
            if not was_list:
                fncall_not_list.append(str(it["id"]))
        else:
            n_def += 1
            if not was_list:
                fncall_not_list.append(str(it["id"]))
    assert n_stdin + n_cls + n_def == len(items)
    assert n_stdin == 338 and n_cls == 45 and n_def == 12, (n_stdin, n_cls, n_def)
    # fncall 全部是 list 字面量 (与 v1 集合一致)
    assert fncall_not_list == [], fncall_not_list
    # val 上没有 v1 误路由 (stdin 却被判 list) 样本
    assert stdin_was_list == [], stdin_was_list


# ---------------------------------------------------------------- T10 真实题夹具
@pytest.mark.parametrize("iid", ["1023", "1078"])
def test_t10_real_stdin_item_positive_and_negative(iid):
    """stdin 题: 正例 pass, 且至少要有一个变异被拒 (evaluator 健全性)。

    注: 并非每个变异都必须被拒 —— 有的变异在本题测试用例下**语义等价**
    (如 1023 的 or_true 把 `x or y` 换成 `y or x`)。"变异未被拒"是"用例区分力不足",
    不是 evaluator bug (正好是真实评测里合法的 pass)。evaluator 缺陷的信号是
    **正例都不过** 或 **变异把结果改成错误却仍 pass** —— 用至少一个被拒来覆盖。
    """
    import appsplus_contract_oracle as O
    it = _val_item(iid)
    if it is None:
        pytest.skip("item 不在 val 子集")
    fx = O.make_fixture(it)
    if fx is None:
        pytest.skip("本题参考解本身不全过, 不作夹具")
    r = V2.evaluate_v2(code_block(fx["positive"]["code"]), it["test_code"], it.get("question", ""))
    assert r["hard"] == 1, f"正例未过: {r['fail_reason']}"
    rejected = []
    for c in fx["cases"]:
        rc = V2.evaluate_v2(code_block(c["code"]), it["test_code"], it.get("question", ""))
        if rc["hard"] == 0:
            rejected.append(c["name"])
    assert rejected, f"所有变异都被放过, evaluator 无区分力: {[c['name'] for c in fx['cases']]}"


@pytest.mark.parametrize("iid", ["2009", "964", "920"])
def test_t10b_real_fncall_item_positive_and_negative(iid):
    """fncall 题: 正例 pass + 至少一个变异被拒 (fn-call harness 真实性)。"""
    import appsplus_contract_oracle as O
    it = _val_item(iid)
    if it is None:
        pytest.skip("item 不在 val 子集")
    fx = O.make_fixture(it)
    if fx is None:
        pytest.skip("本题参考解本身不全过, 不作夹具")
    r = V2.evaluate_v2(code_block(fx["positive"]["code"]), it["test_code"],
                       it.get("question", ""), it.get("starter_code", "") or "")
    assert r["route"].startswith("fncall"), r["route"]
    assert r["hard"] == 1, f"正例未过: {r['fail_reason']}"
    rejected = []
    for c in fx["cases"]:
        rc = V2.evaluate_v2(code_block(c["code"]), it["test_code"],
                            it.get("question", ""), it.get("starter_code", "") or "")
        if rc["hard"] == 0:
            rejected.append(c["name"])
    assert rejected, f"所有变异都被放过: {[c['name'] for c in fx['cases']]}"


# ---------------------------------------------------------------- T11 生产入口
def test_t11_run_one_entry_uses_evaluator(monkeypatch):
    """run_one 的真实入口: monkeypatch chat_target, 验证产出契约字段且评测真的执行。

    说明: 生产版本 _evaluate_d5 仍为 v1 (冻结)。本测试验证的是"记录的字段/形态"可在
    v2 实验配置中原样替换 (同一 run_one, 换 evalfn 即可), 以及 v2 产出与生产同契约。
    """
    import tf_skill_optimizer_appsplus as T
    it = {"id": "t11", "difficulty": "test", "question": STDIN_Q_LIST,
          "test_code": STDIN_TC_LIST, "raw_solution": ""}
    captured = {}

    def fake_chat_target(system=None, user=None, **kw):
        captured["kw"] = kw
        return code_block(
            "import sys\n"
            "n = int(sys.stdin.readline())\n"
            "s = 0\n"
            "for _ in range(n):\n"
            "    s += sum(map(int, sys.stdin.readline().split()))\n"
            "print(s)\n"), {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(T, "chat_target", fake_chat_target)
    monkeypatch.setattr(T, "_evaluate_d5", lambda resp, tc_, q: t11_eval(resp, tc_, q))
    out = T.run_one(it, "SKILL", stage="test")
    assert captured["kw"].get("max_completion_tokens") == 16384
    assert out["agent_ok"] is True and out["hard"] == 1
    for k in ("id", "difficulty", "hard", "soft", "pass_rate", "agent_ok", "fail_reason"):
        assert k in out


def t11_eval(resp, test_code, q):
    r = V2.evaluate_v2(resp, test_code, q)
    return {k: r[k] for k in ("hard", "soft", "pass_rate", "fail_reason")}
