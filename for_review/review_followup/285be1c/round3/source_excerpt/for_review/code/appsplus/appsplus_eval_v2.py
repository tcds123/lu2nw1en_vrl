# Exact evaluator definitions extracted by export_fixture_sources.py; not a runnable optimizer.

FNCALL_TIMEOUT_PER_PAIR = 6.0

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
