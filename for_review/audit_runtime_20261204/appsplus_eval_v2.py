"""APPS-Plus evaluator v2 (2026-12-02, Issue #153 修复; 0 API)。

背景 (为什么需要 v2): 生产 `_evaluate_d5` (d5_function_call_v1) 在"运行时形态"
(load_split(truncate=True) 之后的 test_code) 上按 `isinstance(ast.literal_eval(stdin[0]), list)`
猜路由。纯 stdin 题的**参数恰好是一个列表** (如 `[3, 7]`) 被误送 fn-call harness →
flatten 成位置参数 → 模型读 stdin 的程序拿到空输入。历史 val 57 道 fncall 里 52 道这类。
另有 4 个 fncall harness 自身缺陷 (B/A/D/C, 见 tests/test_appsplus_eval_v2.py 各用例 docstring)。

v2 契约 (与 v1/oracle 的三处区别, 其余保持):
  1. 路由: 在**评测时真正使用的 test_code 形态** (truncate 后) 上用 `contract_oracle.route`
     判定 (stdin[0] 是 list 字面量 **且** 题面/starter 声明带参入口 → fn-call; 否则 stdin)。
     若调用方传入的 test_code 尚未截断, v2 内部先执行同一 `truncate_test_code`, 保证
     "路由形态 == 评测形态" (v1 的缺陷正是两者不一致)。
  2. stdin 路径: 冻结版 `evaluator.evaluate` 原样复用 (代码在 skillopt 包内, 不在本仓库;
     其行为 = 每对子进程 + 逐行 rstrip 比较)。本模块不复制其源码, 只按冻结路径 import。
  3. fn-call 路径: 修正版 harness (见下)。

不修改任何冻结文件: 生产 `_evaluate_d5`、`d5_function_call_v1`、oracle 源文件、历史产物均不动。
本模块只在**离线重判**与**新实验配置 (v2)** 中显式使用。

fn-call harness 修正点 (相对 v1 `_evaluate_fn_call`):
  A 入口签名: `def foo(self, a, b)` 是 class 方法但题面没写 `class Solution` —— 用 class 调用。
    签名从 question → starter_code → 模型代码 (取第一个 def) 依次回退。
  B 输出污染: 被调函数自身 print 会混进 driver 的 stdout → v1 json.loads 整段失败。
    v2 解析**最后一行 JSON**; driver 异常 (ok=None) 显式记 fail 而非静默 0。
  C 类型: v1 `_d5_values_equal` 认为 1 ≠ True (bool≠int)。Python `==` 认为相等;
    本题集期望是"按值相等" → v2 允许 int/float 与 bool 按值比较 (1==True)。
  D 预置导入: v1 只给 `deque/defaultdict/Counter`, `collections.defaultdict` 未定义。
    v2 预置 `import collections` 等常用模块 (与 oracle HDR 同口径)。
  期望值归一复用 oracle `_parse_pair` → `_unwrap_expected` (形态 a/b/c 与 Issue #151 一致)。
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "code")):
    if _p not in sys.path:
        sys.path.append(_p)

import ast  # noqa: E402
import appsplus_contract_oracle as _oracle  # noqa: E402
from json2parquet_skillopt import truncate_test_code  # noqa: E402

RULES_VERSION = "appsplus_eval_v2_20261202"
FNCALL_TIMEOUT_PER_PAIR = 6.0
STDIN_TIMEOUT_PER_PAIR = 6.0


# ---------------------------------------------------------------------------
# 冻结依赖的定位 (源码哈希必须记进 manifest, 否则"冻结"只是口头)
# ---------------------------------------------------------------------------
def _load_skillopt_evaluator():
    base = "/data/zhuldz/skillopt"
    path = os.path.join(base, "skillopt", "envs", "appsplus", "evaluator.py")
    if not os.path.exists(path):
        return None, path
    spec = importlib.util.spec_from_file_location("_skopt_appsplus_evaluator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TIMEOUT_SECONDS = STDIN_TIMEOUT_PER_PAIR
    return mod, path


_EV, _EV_PATH = _load_skillopt_evaluator()


def extract_code(text: str) -> str:
    """与冻结 SkillOpt evaluator 同实现 (包不可用时用同 regex)。"""
    if _EV is not None:
        return _EV.extract_code(text)
    import re
    if not text:
        return ""
    m = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# fn-call harness (v2)
# ---------------------------------------------------------------------------
_FN_PRELUDE = (
    "import json as _J\n"
    "import sys as _S\n"
    "from typing import List, Dict, Set, Tuple, Optional\n"
    "import heapq, math, bisect, itertools, collections\n"
    "from collections import deque, defaultdict, Counter, OrderedDict\n"
    "def _v2_is_num(x):\n"
    "    return isinstance(x, (int, float))\n"
    "def _v2_eq(got, exp):\n"
    "    # C 修复: int/float 与 bool 按值比较 (Python `==` 语义); bool 对 bool 仍看值\n"
    "    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):\n"
    "        return got == exp\n"
    "    if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)):\n"
    "        return len(got) == len(exp) and all(_v2_eq(a, b) for a, b in zip(got, exp))\n"
    "    if isinstance(got, (set, frozenset)) and isinstance(exp, (set, frozenset)):\n"
    "        return got == exp\n"
    "    return got == exp\n"
)


def _sig_from_source(code: str):
    """从模型代码抽第一个 def: (is_class, name)。找 `class X` 内的方法也算 class。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    return True, sub.name
        if isinstance(node, ast.FunctionDef):
            return False, node.name
    return None


def resolve_entry(question: str, starter_code: str, code: str):
    """入口判定 (A 修复)。返回 (is_class, fn_name) 或 None。"""
    kind, name, params = _oracle.question_signature(question or "")
    if kind:
        return kind == "cls", name
    kind, name, params = _oracle.starter_signature(starter_code or "")
    if kind:
        return kind == "def", name
    return _sig_from_source(code)


def _to_runtime_elem(v):
    """JSON 里**原生** list/标量 → 生产/上游保存的字符串形态 (truncate 产物是 str)。

    evaluate_v2(truncate=False) 的调用方可能直接给未序列化形态; 统一到 "str" 再走 oracle,
    与 v1 生产 `_evaluate_fn_call` (`ast.literal_eval(stdins[i])`) 的输入一致。
    """
    if isinstance(v, str):
        return v
    return json.dumps(v)


def _parse_expected(stdins, stdouts, n):
    """复用 oracle `_parse_pair` (fn-call 期望形态 a/b/c + Issue #151)。

    与 v1 `_evaluate_fn_call` 的差异: v1 做 `args = ast.literal_eval(stdins[i])` 后**展开为
    位置参数** (`sol.f(*args)`); stdin 元素本身是 list 字面量时 (「参数就是这一个 list」),
    这会 flatten。v2 把 stdin 元素当作**单个参数**传递 (`args=[stdin_elem]`), 与上游保存形态
    (str(参数值), 参考解调用为 f(x) 且 x 是该 list) 一致; 与生产 `sol.f(...)` 行为不同的只是
    这种 list-valued 参数。
    """
    pairs = []
    for i in range(n):
        elem = stdins[i]
        if not isinstance(elem, str):
            elem = json.dumps(elem)
        ok, raw, _sin, expected = _oracle._parse_pair(elem, _to_runtime_elem(stdouts[i]), "fncall_cls")
        if not ok:
            return None, f"pair {i}: {raw}"
        pairs.append((raw, expected, _raw_out(elem, stdouts[i])))
    return pairs, None


def _raw_out(elem, out):
    """保存的期望原文 literal_eval (未剥壳), 用于形态 1 的联动剥壳。"""
    o = _to_runtime_elem(out)
    try:
        return ast.literal_eval(o)
    except Exception:
        return None


def _run_pair(temp_dir, idx, solution_name, call, expected):
    """跑一对 fn-call 用例。返回 (ok_or_None, detail)。ok=None 表示 harness 输出不可解析。"""
    driver = (
        _FN_PRELUDE
        + f"_S.path.insert(0, {temp_dir!r})\n"
        + f"from {solution_name} import *  # noqa: F401,F403\n"
        + call + "\n"
        + "exp = " + repr(expected) + "\n"
        + "print(_J.dumps({'ok': bool(_v2_eq(got, exp)), 'got_repr': repr(got)[:400]}))\n"
    )
    dpath = os.path.join(temp_dir, f"_v2_pair_{idx}.py")
    with open(dpath, "w", encoding="utf-8") as f:
        f.write(driver)
    try:
        r = subprocess.run([sys.executable, dpath], capture_output=True, text=True,
                           timeout=FNCALL_TIMEOUT_PER_PAIR, cwd=temp_dir,
                           stdin=subprocess.DEVNULL)  # 不继承调用方 stdin
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    if r.returncode != 0:
        return False, f"RuntimeError: {r.stderr.strip()[-300:]}"
    # B 修复: 被调函数可能自己 print → 取最后一行 JSON
    for line in reversed(r.stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except Exception:
            continue
        if isinstance(j, dict) and "ok" in j:
            if j["ok"]:
                return True, ""
            return False, f"mismatch: got={j.get('got_repr', '')[:200]} exp={expected!r}"[:400]
    return None, f"no parseable output: {r.stdout.strip()[-200:]}"


def _unwrap_expected_v2(raw_out, single=None):
    """形态 1 的期望: 原文先按 oracle 规则剥壳; 若剥出的是 1 元素 list 且 args[0] 为 list,
    再剥一层 (与 `[[4, 5]]` / `[[6]]` 两种包装共存的情况对齐)。失败返回 None。"""
    if raw_out is None:
        return None
    exp = _oracle._unwrap_expected(raw_out, [single] if single is not None else None)
    if isinstance(exp, list) and len(exp) == 1 and isinstance(single, (list, tuple)):
        return exp[0]
    return exp


def _call_shapes(args, expected, raw_out=None):
    """一对用例的可能调用形态 (期望值随剥壳层级联动)。

    上游 fn-call 题的 stdin 元素有两种保存语义, 历史数据混用:
      形态 1 单 list 参数 —— `[3, 7]` 表示**一个** list 参数 (uniquePaths(m, n) 这类题的
            m/n 被合并保存, 参考解读 args[0]); 调用为 f([3, 7]), 期望是标量。
      形态 2 args 列表   —— `[1, 2, 3]` 表示三个参数; 调用为 f(1, 2, 3), 期望原样。
    oracle schema 按形态 2 解析。v2 先按形态 2 判; 若该形态下用例不 pass, 再试形态 1。
    仅当元素是 2+ 元素 list 时才需要形态 1; 1 元素元素两形态等价。
    """
    out = [(", ".join(repr(a) for a in args), expected)]
    if isinstance(args, list) and len(args) >= 2:
        exp1 = _unwrap_expected_v2(raw_out, next((a for a in args if isinstance(a, (list, tuple))), None))
        if exp1 is not None:
            out.append((repr(args), exp1))
    return out


def evaluate_fncall(code_extracted: str, test_code_runtime: str, question: str, starter_code: str = ""):
    """fn-call 契约评测。返回与 SkillOpt evaluate 同契约 + route 元数据。"""
    if not code_extracted:
        return _mk(0, 0.0, -3.0, "EmptyCode: extraction failed", "EmptyCode", code_extracted)
    ent = resolve_entry(question, starter_code, code_extracted)
    if not ent:
        return _mk(0, 0.0, -3.0, "no_signature: question/starter/code 均无 def",
                   "NoSignature", code_extracted)
    is_class, fn_name = ent
    try:
        obj = json.loads(test_code_runtime)
    except Exception:
        return _mk(0, 0.0, -3.0, "NoTests: test_code not JSON", "NoTests", code_extracted)
    stdins = (obj or {}).get("stdin") or []
    stdouts = (obj or {}).get("stdout") or []
    n = min(len(stdins), len(stdouts))
    if n == 0:
        return _mk(0, 0.0, -3.0, "NoTests: zero pairs", "NoTests", code_extracted)
    pairs, err = _parse_expected(stdins, stdouts, n)
    if pairs is None:
        return _mk(0, 0.0, -3.0, f"TestFormatError: {err}", "TestFormatError", code_extracted)

    passed, first = 0, None
    with tempfile.TemporaryDirectory() as td:
        name = "_v2_solution"
        with open(os.path.join(td, name + ".py"), "w", encoding="utf-8") as f:
            f.write(code_extracted + "\n")
        for i, (args, expected, raw_out) in enumerate(pairs):
            cands = _call_shapes(args, expected, raw_out)
            ok, detail = None, ""
            for ci, (args_repr, exp) in enumerate(cands):
                call = (f"sol = Solution(); got = sol.{fn_name}({args_repr})" if is_class
                        else f"got = {fn_name}({args_repr})")
                ok, detail = _run_pair(td, i, name, call, exp)
                if ok is not False:
                    break  # 过 / harness 不可解析 (构造错误, 换形态无意义)
            if ok is True:
                passed += 1
            elif first is None:
                first = detail if ok is False else f"harness_unparseable: {detail}"
    pr = passed / n
    hard = 1 if pr >= 1.0 else 0
    return _mk(hard, pr, pr, "" if hard else (first or "Some tests failed")[:400],
               "" if hard else "PartialFailure", code_extracted)


def _mk(hard, soft, pass_rate, fail_reason, error_type, code):
    return {"hard": hard, "soft": soft, "pass_rate": pass_rate,
            "fail_reason": (fail_reason or "")[:500], "error_type": error_type, "code": code}


# ---------------------------------------------------------------------------
# 路由 + 统一入口
# ---------------------------------------------------------------------------
def runtime_test_code(test_code: str) -> str:
    """评测形态 = 截断形态 (与 load_split(truncate=True) 一致)。

    小用例 (≤ max_pairs 且均 ≤ max_case_bytes) 截断是**值不变**操作, 但冻结实现会按
    用例大小**重排**。v1 生产正是以重排后的顺序跑, 本函数保持该行为 (逐个位置比较, 顺序无关);
    但对 "stdin[0] 决定路由" 的语义, 重排会让 route_fast 与 runtime 不一致, 故 is_noop 时原样返回。
    """
    return truncate_test_code(test_code)


def truncate_is_noop(test_code: str) -> bool:
    """小用例集: truncate 不改值 (仅可能重排)。用于判断 route_fast 是否必须走截断形态。"""
    try:
        rt = truncate_test_code(test_code)
        a = json.loads(test_code)
        b = json.loads(rt)
        return sorted(map(repr, a.get("stdin") or [])) == sorted(map(repr, b.get("stdin") or [])) \
            and sorted(map(repr, a.get("stdout") or [])) == sorted(map(repr, b.get("stdout") or []))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# stdin 判定协议 (Issue #157: 单次判定不可复现 → 重复多数)
# ---------------------------------------------------------------------------
STDIN_VERDICT_K = 3          # 默认重复次数; 多数票 = k//2+1 (k=3 → 2)
STDIN_VERDICT_SEED = 0       # 固定 tie-break (平票时取 tie_break 票)


def _run_stdin_program(code_path, test_code_runtime, timeout_per_pair, program_input=None):
    """跑一次 stdin 程序于全部 pair。返回 (n_pass, n_run, per_trial_hard)。

    program_input: 给出 str 时直接作为该次调用的 stdin (单次口径等价物, 不读 test_code)。
    """
    if program_input is not None:
        pairs = [(program_input, None)]
    else:
        obj = json.loads(test_code_runtime)
        stdins = obj.get("stdin") or []
        stdouts = obj.get("stdout") or []
        n = min(len(stdins), len(stdouts))
        pairs = [(str(stdins[i]), str(stdouts[i])) for i in range(n)]
    if not pairs:
        return 0, 0, 0
    n = len(pairs)
    passed = 0
    for stdin, expected in pairs:
        try:
            r = subprocess.run([sys.executable, code_path], input=stdin, capture_output=True,
                               text=True, timeout=timeout_per_pair)
            ok = r.returncode == 0 and _norm_out(r.stdout) == _norm_out(expected)
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            passed += 1
    hard = 1 if passed == n else 0  # 全部 pair 通过才算 hard (与冻结 evaluator 同口径)
    return passed, n, hard


def _norm_out(s):
    return "\n".join(line.rstrip() for line in (s or "").rstrip().splitlines())


def _phase_runner(program_input):
    """把单次口径的 stdin 程序调用 (生产 evaluator 的 stdin harness) 包装成协议 runner。"""

    def run(code_path, test_code_runtime, timeout_per_pair):
        return _run_stdin_program(code_path, test_code_runtime, timeout_per_pair,
                                  program_input=program_input)

    return run


def stdin_verdict(program_input: str, code_path: str, k: int = STDIN_VERDICT_K,
                  tie_break: int = 0, timeout_per_pair: float = STDIN_TIMEOUT_PER_PAIR) -> dict:
    """协议入口, 参数顺序便于直接接生产 stdin harness。返回同 stdin_majority_k。"""
    return stdin_majority_k(code_path, None, k=k, tie_break=tie_break,
                            timeout_per_pair=timeout_per_pair, runner=_phase_runner(program_input))


def stdin_verdict_v2(prediction_text: str, test_code: str, question: str = "",
                     starter_code: str = "", k: int = STDIN_VERDICT_K, tie_break: int = 0,
                     timeout_per_pair: float = STDIN_TIMEOUT_PER_PAIR) -> dict:
    """stdin 判定协议 (与 `evaluate_v2` 同入参): 抽取代码 → 用冻结 evaluator 的
    `parse_test_pairs` 构造逐对输入 → 对每对**重复 k 次执行并取逐对多数**, 全部对多数通过
    → hard=1。

    与单次 `evaluate_v2` 的口径关系: 单次 = 每对只跑一次; 本协议对同一对观察 k 次。
    输入构造与比较函数与冻结 evaluator 完全同源 (parse_test_pairs + _normalize_stdout),
    因此对稳定程序结果必然一致; 只改变"抖动程序"的收敛点。
    返回 {hard, pass_rate, trials_by_pair, reason}。
    """
    trials = stdin_pair_trials(prediction_text, test_code, k=k, timeout_per_pair=timeout_per_pair)
    hard = trials["hard"]
    pr = trials["pass_rate"]
    return {"hard": hard, "pass_rate": pr, "n_pairs": trials["n_pairs"],
            "trials_by_pair": trials["trials_by_pair"], "reason": trials["reason"]}


def stdin_pair_trials(prediction_text: str, test_code: str, k: int = STDIN_VERDICT_K,
                      timeout_per_pair: float = STDIN_TIMEOUT_PER_PAIR) -> dict:
    """逐对 k 次执行; 逐对多数决定该对成败; 全部对通过 → hard=1。"""
    if _EV is None:
        raise RuntimeError(f"SkillOpt evaluator 不可用: {_EV_PATH}")
    code = extract_code(prediction_text)
    pairs = _EV.parse_test_pairs(runtime_test_code(test_code))
    if not pairs:
        return {"hard": 0, "pass_rate": -3.0, "n_pairs": 0, "trials_by_pair": [],
                "reason": "NoTests"}
    need = k // 2 + 1
    per_pair, reasons = [], []
    for stdin, expected in pairs:
        hits, last = [], ""
        for _ in range(k):
            ok = 0
            try:
                r = subprocess.run([sys.executable, "-c", code], input=stdin, capture_output=True,
                                   text=True, timeout=timeout_per_pair)
                ok = int(r.returncode == 0
                         and _EV._normalize_stdout(r.stdout) == _EV._normalize_stdout(expected))
            except subprocess.TimeoutExpired:
                last = "timeout"
            hits.append(ok)
            if not ok:
                last = last or "mismatch/rc"
        passed = 1 if sum(hits) >= need else 0
        per_pair.append({"pass": passed, "hits": hits})
        if not passed:
            reasons.append(last or "mismatch")
    n = len(per_pair)
    n_ok = sum(x["pass"] for x in per_pair)
    return {"hard": 1 if n_ok == n else 0, "pass_rate": n_ok / n, "n_pairs": n,
            "trials_by_pair": per_pair, "reason": "" if n_ok == n else "; ".join(reasons[:3])}


def stdin_majority_k(code_path: str, test_code_runtime: str, k: int = STDIN_VERDICT_K,
                     tie_break: int = 0, timeout_per_pair: float = STDIN_TIMEOUT_PER_PAIR,
                     runner=None) -> dict:
    """stdin 题**统一判定协议**: 同一程序重复 k 次, hard = 多数票; 平票取 tie_break。

    与单次 `V2.evaluate_v2` 的关系: evaluate_v2 的 stdin 路径与本次子进程直接执行语义相同
    (每对子进程 + 逐行 rstrip)。唯一区别: 本协议不设外层 `6s*len+30s` 总闸, 逐 pair 各 6s。
    并发饱和时紧贴子进程时限的程序 (已核实: 4519, pair1 模逆 ~2.18s vs 6s/8s 时限) 在单次
    口径下 0/1 漂浮; 重复多数可稳定定结论 (串行 394×5 实测 0 不稳、279)。
    返回 {hard, trials, n_pass, n_run, majority}。k 建议奇数 (3/5); 偶数必须给 tie_break。
    """
    run = runner or _run_stdin_program
    trials, pass_total, run_total = [], 0, 0
    for _ in range(k):
        p, n, h = run(code_path, test_code_runtime, timeout_per_pair)
        run_total += n
        if n:
            trials.append(1 if p == n else 0)
        else:
            trials.append(None)
    if not trials or all(t is None for t in trials):
        return {"hard": 0, "trials": trials, "n_pass": 0, "n_run": 0, "majority": 0}
    n_pass = sum(1 for t in trials if t == 1)
    need = k // 2 + 1
    hard = 1 if n_pass >= need else (tie_break if (k % 2 == 0 and n_pass == k // 2) else 0)
    return {"hard": hard, "trials": trials, "n_pass": n_pass, "n_run": run_total,
            "majority": need}


def route_fast(test_code: str, question: str, starter_code: str = ""):
    """只读路由 (0 子进程), 用于**候选采样前**决定 stdin/fn-call。

    小用例集: 在原始形态上路由 —— 与截断形态的每 pair 值完全相同, 但 stdin[0] 不被重排,
    路由判定稳定。大用例集 (截断会丢用例): 在截断形态上路由, 与评测形态一致。
    """
    shape = test_code if truncate_is_noop(test_code) else runtime_test_code(test_code)
    return route_runtime(shape, question, starter_code)


def route_runtime(runtime_tc: str, question: str, starter_code: str = ""):
    try:
        obj = json.loads(runtime_tc)
        si = (obj.get("stdin") or [""])[0]
    except Exception:
        return "stdin", "test_code_not_json", None
    si = si if isinstance(si, str) else json.dumps(si)
    r = _oracle.route(si, question or "", starter_code or "")
    ev = r["route_evidence"] + (" | " + ",".join(r["tags"]) if r["tags"] else "")
    return r["task_type"], ev, r["entry"]


def evaluate_v2(prediction_text: str, test_code: str, question: str, starter_code: str = "",
                truncate: bool = True) -> dict:
    """v2 统一入口 (与生产 evaluate 同契约, 外加 route/rules 元数据)。

    truncate=True: 内部按运行时不变量先截断 (推荐; 等于生产 run_one 看到的形态)。
    truncate=False: 调用方已传运行时形态 (load_split 之后的 test_code)。
    """
    code = extract_code(prediction_text)
    rt = runtime_test_code(test_code) if truncate else test_code
    tt, ev, entry = route_runtime(rt, question, starter_code)
    if tt == "stdin":
        if _EV is None:
            raise RuntimeError(f"SkillOpt evaluator 不可用: {_EV_PATH}")
        r = _EV.evaluate(prediction_text, rt)
    else:
        r = evaluate_fncall(code, rt, question, starter_code)
    return {"hard": r.get("hard"), "soft": r.get("soft"), "pass_rate": r.get("pass_rate"),
            "fail_reason": r.get("fail_reason", ""), "error_type": r.get("error_type", ""),
            "code": r.get("code", ""), "route": tt, "route_evidence": ev, "entry": entry}


# ---------------------------------------------------------------------------
# 冻结 manifest
# ---------------------------------------------------------------------------
def _sha(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def evaluator_source_sha256() -> str:
    """本模块源码哈希 —— 即契约哈希 (改本文件 = 新契约 = 新 hash)。"""
    return _sha(os.path.abspath(__file__))


def dependency_manifest() -> dict:
    """v2 依赖的全部**外部源码**哈希。任何一项变化都意味着契约变化。"""
    return {
        "rules_version": RULES_VERSION,
        "evaluator_v2_sha256": evaluator_source_sha256(),
        "contract_oracle_sha256": _sha(_oracle.__file__),
        "skillopt_evaluator_path": _EV_PATH,
        "skillopt_evaluator_sha256": _sha(_EV_PATH),
        "truncate_impl": "code/json2parquet_skillopt.py:truncate_test_code",
        "fncall_timeout_per_pair": FNCALL_TIMEOUT_PER_PAIR,
        "stdin_timeout_per_pair": STDIN_TIMEOUT_PER_PAIR,
    }
