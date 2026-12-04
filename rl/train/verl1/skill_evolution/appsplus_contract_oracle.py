"""APPS-Plus 题目契约 oracle (0 API, 只用 raw_solution).

目的 (P0-2): 在**运行参考解**的前提下, 判定每道题的评测契约是否可用:
  - 接口路由真的对吗 (stdin 题被当 fn-call / fn-call 题被当 stdin)?
  - 题面里的 def 签名和真实入口一致吗?
  - 测试输入/期望输出本身能不能被解析、参考解能不能在**保存的期望输出**上通过?

输出每题一个 contract 记录 (task_type / entry / n_pairs / oracle_pass_rate / defect tags),
供:
  1) raw_solution 正反例回归夹具 (fixture): 参考解必须 pass, 删一行的变异体必须 fail;
  2) 评测器重构前后的差分回归 (rules_v1 vs v2 应在"无缺陷题"上给同一结论);
  3) 客观隔离坏题 (坏题不进入失败池, 也不进入门控分母)。

⚠️ 边界 (用户指令原文): "raw_solution 仅用于验证 evaluator, 不注入 Skill 学习。"
本模块只读 raw_solution, 绝不把参考解或其片段写入任何 skill / 经验池 / prompt。

流派命名 (与 Issue #146 对齐):
  stdin      题目 pipe 输入 → 打印输出 (`def main()` / 顶层读 input()), 任何 def 名都可以
  fncall_def 题面是独立函数签名, 测试按 `fn(args)` 调用
  fncall_cls 题面是 `class Solution` 方法签名, 测试按 `Solution().fn(args)` 调用
数据里还有一类上游缺陷: starter_code 写成 `def X():` 但输入是管道 (buf) → 按 stdin 处理,
并打 tag `starter_fn_is_stdin` (题面与该契约冲突, 属 #146 "题面与附加指令冲突" 的一个来源)。

依赖: 只依赖标准库 + skillopt 的 extract_code。
"""
import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile

# json2parquet_skillopt 在 code/ 下 (生产 import 路径), 不在本目录
for _p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"),
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

_STDIN_TIMEOUT = 10       # 每对用例
_FNCALL_TIMEOUT = 6       # 与 tf_skill_optimizer_appsplus._D5_TIMEOUT_PER_PAIR 一致
_PER_ITEM_BUDGET = 120    # 单题总预算 (秒), 超了放弃剩余用例并标 defect


def _run_killed(argv, timeout, **kw):
    """subprocess.run + 超时整组 kill。

    直接 subprocess.run(..., timeout=) 只杀 shell 直系子进程; 参考解若 fork 出孙进程并
    抓住 stdout 管道, communicate() 会一直等 pipe EOF → 超时形同虚设 (P0-2 回归夹具实测:
    一题 CPU 跑满 10 分钟仍未返回)。这里用 start_new_session 建进程组, 超时 killpg。

    注意 (2026-12-01, issue #28l): Popen 与 subprocess.run 不同 —— **text=True 只作用于
    Popen 自己开的管道, stdin=PIPE 要显式 text 模式**。老实现传 text=True 却不给
    stdin=PIPE, 子进程的 stdin 继承自父进程 (无输入) → communicate(input=str) 抛 TypeError
    被吞成"运行失败"。凡是 stdin 用例一律读成"EOF when reading a line" → 2454 道 stdin
    题的正例在夹具里全部判 fail。修正: 用 binary 模式, 自己 encode/decode。
    """
    kw.pop("text", None)
    enc = kw.pop("encoding", None) or "utf-8"
    kw.pop("errors", None)
    inp = kw.pop("input", None)
    if inp is not None and not isinstance(inp, bytes):
        inp = str(inp).encode(enc, errors="replace")
    # communicate(input=...) 只往 Popen 打开的 stdin 管道写; 不显式给 PIPE 子进程会
    # 继承父进程的 stdin (无输入)。
    if inp is not None:
        kw.setdefault("stdin", subprocess.PIPE)
    proc = subprocess.Popen(argv, start_new_session=True, **kw)
    try:
        out, err = proc.communicate(input=inp, timeout=timeout)
        dec = lambda b: b.decode(enc, errors="replace") if isinstance(b, bytes) else b
        return proc.returncode, dec(out), dec(err)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise

HDR = ("from typing import *  # noqa\n"
       "from collections import *  # noqa\n"
       "import heapq, math, bisect, itertools, sys  # noqa\n")

# 注意: 用 re.S 让签名可以跨行 —— 旧 regex (无 DOTALL + 要求 def 前无换行) 在
# `\n\ndef foo(` 这种位置失配, 是 Issue #146 的根因之一。
_CLS_SIG = re.compile(r"class\s+Solution\b.*?\n\s*def\s+(\w+)\s*\(self\s*,?\s*(.*?)\)\s*(?:->|:)",
                      re.S)
_DEF_SIG = re.compile(r"^\s*def\s+(\w+)\s*\((.*?)\)\s*(?:->|:)", re.M | re.S)


def _split_params(raw):
    """把参数列表字符串切成参数名 (忽略类型注解/默认值/嵌套括号里的逗号)。"""
    out, depth, cur = [], 0, ""
    for ch in raw + ",":
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            name = cur.strip().split(":")[0].split("=")[0].strip()
            if name and name not in ("self", "*", "/"):
                name = name.lstrip("*")
                if name:
                    out.append(name)
            cur = ""
        else:
            cur += ch
    return out


def question_signature(question: str):
    """题面里声明的入口: ('cls'|'def'|None, name, params|None)。只取**第一个**签名。"""
    m = _CLS_SIG.search(question)
    if m:
        return "cls", m.group(1), _split_params(m.group(2))
    m = _DEF_SIG.search(question)
    if m:
        return "def", m.group(1), _split_params(m.group(2))
    return None, None, None


def starter_signature(starter_code: str):
    """starter_code 里声明的入口 (仅 'def'); 无 starter_code 返回 None。"""
    if not starter_code or not starter_code.strip():
        return None, None, None
    m = _DEF_SIG.search(starter_code)
    if m:
        return "def", m.group(1), _split_params(m.group(2))
    return None, None, None


def question_is_pipe(question: str) -> bool:
    """题面是不是管道 style (读 stdin)。"""
    ql = question.lower()
    return bool(re.search(r"\bstdin\b|\bstandard input\b", ql))


_PIPE_HINT = re.compile(r"\bstdin\b|\bstandard input\b|\binput\(\)|\bfrom sys import|\breadline\b", re.I)


def route(stdin_sample: str, question: str, starter_code: str):
    """判定 task_type + entry。返回 dict(task_type, entry, route_evidence, tags)。

    判定顺序 (与 Issue #146 对齐):
      1. 题面/ starter 声明了**带参**函数入口 且 stdin[0] 是 list 字面量 → fn-call
         (上游 fn-call 测试的保存形态就是 str(list of args))。
      2. 否则 stdin。对 list 字面量样例再分两种:
         - 题面是管道风格 (stdin/标准输入/input()) 或声明了零参入口 → pipe_with_list_example:
           输入恰好是一个列表 (如 n=1, a=[..]), "看着像参数表" 是巧合, 不是 fn-call 契约。
         - 题面没有任何管道线索 → 记 `ambiguous_list_route` (证据不足, 需人工确认)。
    """
    sig_kind, sig_name, sig_params = question_signature(question)
    st_kind, st_name, st_params = starter_signature(starter_code)
    try:
        is_list = isinstance(ast.literal_eval(stdin_sample) if isinstance(stdin_sample, str) else stdin_sample, list)
    except Exception:
        is_list = False
    entry_kind = sig_kind or st_kind
    has_params = bool(sig_params or st_params)
    pipe_style = bool(_PIPE_HINT.search(question or ""))

    if is_list and entry_kind and has_params:
        entry = sig_name or st_name
        return {"task_type": "fncall_cls" if entry_kind == "cls" else "fncall_def",
                "entry": entry, "question_sig": (sig_kind, sig_name, sig_params),
                "starter_sig": (st_kind, st_name, st_params),
                "route_evidence": "stdin[0] list literal + declared function signature with params",
                "tags": []}

    tags = []
    if is_list:
        if sig_kind == "cls":
            # fn-call 题 (class Solution + list 参数 + fn-call 期望输出) 题面可能不含管道词:
            # 属"数据留存/形态混用", 不是 ambiguity —— 测试形态仍按 fn-call 约定保存
            tags.append("fncall_meta_with_formatted_io")
        elif pipe_style or (entry_kind and not has_params):
            tags.append("pipe_with_list_example")
        else:
            tags.append("ambiguous_list_route")
    if sig_kind == "cls" and not (is_list and has_params):
        tags.append("class_sig_but_pipe_io")
    if st_kind == "def" and not has_params and pipe_style:
        tags.append("starter_fn_is_stdin")
    return {"task_type": "stdin", "entry": sig_name or st_name,
            "question_sig": (sig_kind, sig_name, sig_params),
            "starter_sig": (st_kind, st_name, st_params),
            "route_evidence": "stdin[0] list literal but pipe contract" if is_list else "stdin[0] not a list literal",
            "tags": tags}


# --------------------------------------------------------------------------
# 执行工具
# --------------------------------------------------------------------------
def _coerce_arg(val):
    """stdin 元素类型恢复: 引号字符串 → json; true/false/null; 旧版 `'\\"babad\\"'` 双重转义。"""
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
            inner = s[1:-1]
            try:
                return json.loads(s)
            except Exception:
                try:
                    return json.loads(inner)
                except Exception:
                    return inner
        if s == "true":
            return True
        if s == "false":
            return False
        if s in ("null", "None"):
            return None
        try:
            return json.loads(s)
        except Exception:
            return s
    if isinstance(val, list):
        return [_coerce_arg(x) for x in val]
    return val


def to_str(x):
    """期望值 → 规范化字符串 (与 stdin 输出的 _normalize_stdout 同口径: 逐行 rstrip + strip)。"""
    if isinstance(x, bool):
        return "True" if x else "False"
    if isinstance(x, str):
        return "\n".join(line.rstrip() for line in x.splitlines()).strip()
    if isinstance(x, (list, tuple)):
        return "\n".join(line.rstrip() for line in "\n".join(to_str(v) for v in x).splitlines()).strip()
    return repr(x) if not isinstance(x, (int, float)) else str(x)


def _norm_stdout(s):
    return "\n".join(line.rstrip() for line in str(s).splitlines()).strip()


def _values_equal(a, b):
    """fn-call 返回值比较 (类型感知, 严格保序)。"""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        return a == b
    return a == b


def run_stdin(code: str, stdin_text: str, timeout=_STDIN_TIMEOUT):
    """跑参考解: 返回 (ok, out_or_err)。"""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "solution.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(HDR + "\n" + code + "\n")
        try:
            rc, out, err = _run_killed([sys.executable, p], timeout, input=stdin_text,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except subprocess.TimeoutExpired:
            return False, "Timeout"
        if rc != 0:
            return False, "RuntimeError: " + err.strip()[-300:]
        return True, out


_EQ_SRC = '''
def _eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        return a == b
    return a == b
'''

_DRIVER = ('''import json as _J, sys as _S
from typing import List, Dict, Set, Tuple, Optional  # noqa
import heapq  # noqa
from collections import deque, defaultdict, Counter  # noqa
''' + _EQ_SRC + "\n{solution}\n\n{call}\n"
   "exp = {expected!r}\nprint(_J.dumps({{\"ok\": bool(_eq(got, exp))}}))\n")


def run_fncall(code: str, is_cls: bool, entry: str, args, expected, timeout=_FNCALL_TIMEOUT):
    """按 fn-call 契约跑一对。返回 (ok, detail)。"""
    call = (f"sol = Solution(); got = sol.{entry}({', '.join(repr(a) for a in args)})"
            if is_cls else f"got = {entry}({', '.join(repr(a) for a in args)})")
    driver = _DRIVER.format(solution=code, call=call, expected=expected)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "driver.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(driver)
        try:
            rc, out, err = _run_killed([sys.executable, p], timeout,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=td)
            if rc != 0:
                return False, "RuntimeError: " + err.strip()[-300:]
            return bool(json.loads(out.strip().splitlines()[-1])["ok"]), ""
        except subprocess.TimeoutExpired:
            return False, "Timeout"
        except Exception:
            return False, "no parseable output: " + out.strip()[-120:]


def _unwrap_expected(raw_out, args=None):
    """fn-call 期望值的保存形态 → 标量期望 (Issue #151)。

    上游三种形态混用:
      a) `[[10]]` / `[[True]]`   —— 单用例, 期望本身被包成 1 元素 list
      b) `[[[1,2],[3]]]`         —— 期望本身是多元素 list (a 的歧义面: 不能剥)
      c) `[['"bab"']]`           —— 字符串参数题的保存形: 每对内是 args, 期望取 args 剥引号
    旧实现只剥 `raw_out[0]`, 形态 a 得到 `[True]`、形态 c 得到 `'"bab"'`, 两者都不等于参考解返回值,
    参考解与模型一起假失败 (D2′ 的 "val 21/28 坏题" 由此产生)。
    歧义面 a/b: 参数不是字符串时 (单参数且单元素 list) 按 a 处理, 两层 list 期望 (b) 保留原样。
    """
    if not isinstance(raw_out, list):
        return _coerce_arg(raw_out)
    if len(raw_out) == 1:
        inner = raw_out[0]
        if isinstance(inner, list):
            # 空期望 (inner=[]) 是合法输出 (如 letter-combinations 输入 "" → [])，不可索引 (Issue #169, id 1348)。
            # 形态 a/c 都需 inner 非空才能剥; 直接在 _coerce_arg(inner) 统一返回 [] 即可。
            if not inner:
                return _coerce_arg(inner)
            # 形态 c: 字符串参数 → 取 args[0] 的剥引号值 (与 run_fncall 传入的实参一致)
            if args is not None and len(args) == 1 and isinstance(args[0], str) and all(isinstance(x, str) for x in inner):
                return _coerce_arg(inner[0])
            # 形态 a: 1 元素 list 包装 (标量或字符串)
            if len(inner) == 1:
                return _coerce_arg(inner[0])
        return _coerce_arg(inner)
    return _coerce_arg(raw_out)


def _parse_pair(stdin_raw, stdout_raw, task_type):
    """解析一对用例 → (ok, args/None, stdin_text/None, expected)。"""
    if task_type == "stdin":
        return True, None, str(stdin_raw), _norm_stdout(stdout_raw)
    try:
        raw_args = ast.literal_eval(stdin_raw) if isinstance(stdin_raw, str) else stdin_raw
    except Exception as e:
        return False, f"StdinParseError: {e!r}", None, None
    if not isinstance(raw_args, list):
        return False, f"StdinShapeError: {type(raw_args).__name__}", None, None
    args = [_coerce_arg(a) for a in raw_args]
    try:
        raw_out = ast.literal_eval(stdout_raw) if isinstance(stdout_raw, str) else stdout_raw
    except Exception as e:
        return False, f"StdoutParseError: {e!r}", None, None
    expected = _unwrap_expected(raw_out, args)
    return True, args, None, expected


_CALL_LINE = re.compile(r"^(\s+)(\w+)\(\)\s*$", re.M)


def _top_level_free(code):
    """判定: 模块层是否已经有入口调用 (真正会执行的语句, 不是 def/import/docstring)。

    APPS interview 参考解有两种形态:
      a) 顶层直接 `q = int(stdin.readline()) ...` (无 main 函数) → 模块层有执行语句
      b) 全部包在 `def zirsm(): ...` 里, 末尾顶格写一行 `zirsm()` → 入口调用在模块层
      c) 全部包在 def 里, 文件末尾**没有任何调用** → 参考解从不执行 (上游保存缺陷)
    解析失败时按 "有执行语句" 处理 (宁可少打 tag, 不多打)。
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, (ast.Constant, ast.Str)):
            continue  # docstring / 裸字面量
        if isinstance(node, ast.If):  # `if __name__ == '__main__':` 守卫本身不算
            continue
        return True
    return False


def call_entry_guard(code):
    """若题面声明了无参入口 `def X():` 且模块层从不调用它, 返回 `X()`; 否则 None。

    只用于**验证 evaluator** (用户指令: raw_solution 仅用于验证 evaluator)。没被调用的
    入口来自题面签名, 不含参考解任何实现细节。
    """
    m = re.search(r"^\s*def\s+(\w+)\s*\(\s*\)\s*(?:->[^:]+)?:", code, re.M)
    if not m:
        return None
    name = m.group(1)
    if re.search(r"(?m)^\s*" + re.escape(name) + r"\s*\(\s*\)\s*$", code):
        return None  # 已经被顶层调用过 → 不是"从未执行"形态
    # 只验证 documented invocation form: `if __name__ == '__main__': <entry>()`
    return f"if __name__ == '__main__':\n    {name}()", name


def apply_entry_guard(code: str):
    """返回 (code_with_guard, guard_line_or_None)。guard 已被题面自身调用时原样返回。"""
    g = call_entry_guard(code)
    if not g:
        return code, None
    guard, name = g
    return code + "\n\n" + guard + "\n", name


def _check_with(sol, rec, stdins, stdouts, rt, n, is_cls):
    """用给定解法在 n 对用例上跑一遍, 返回 (passed, fail_examples)。"""
    passed, fails = 0, []
    for i in range(n):
        ok_parse, a, s_in, expected = _parse_pair(stdins[i], stdouts[i], rt["task_type"])
        if not ok_parse:
            rec["parse_errors"] = rec.get("parse_errors", 0) + 1
            if len(fails) < 3:
                fails.append(f"pair {i}: {a}")
            continue
        if rt["task_type"] == "stdin":
            ok, out = run_stdin(sol, s_in)
            ok = ok and _norm_stdout(out) == expected
            detail = out
        else:
            if not rt["entry"]:
                return passed, fails + ["no_entry_name"]
            ok, detail = run_fncall(sol, is_cls, rt["entry"], a, expected)
        if ok:
            passed += 1
        elif len(fails) < 3:
            fails.append(f"pair {i}: {str(detail)[:200]}")
    return passed, fails


def check_item(item):
    """对一道题跑参考解并给出 contract 记录 (0 API)。

    路由判定 (route) 用原始 stdin; 计分用 truncate_test_code 形态 (与运行时同一形态,
    否则通过率不可比)。两者若不一致 → tag `truncate_changes_route`, 说明题本身对截断敏感。
    """
    import json as _json
    from json2parquet_skillopt import truncate_test_code
    rec = {"id": str(item["id"]),
           "defects": [], "n_pairs": 0, "oracle_pass": 0, "oracle_pass_rate": 0.0,
           "fail_examples": []}
    try:
        tc = json.loads(item["test_code"]) if isinstance(item["test_code"], str) else item["test_code"]
    except Exception as e:
        rec["defects"].append("test_code_not_json")
        rec["fail_examples"].append(f"json: {e!r}")
        return rec
    stdins = (tc or {}).get("stdin") or []
    stdouts = (tc or {}).get("stdout") or []
    # data_with_id.json 里 fn-call 题的 stdin[0] 是**原生 list**, 而 split/parquet 里是 str(list)。
    # 统一成字符串形态再走下游 (str 元素原样保留; 否则 str() 会变成 Python repr)。
    stdins = [x if isinstance(x, (str, list, dict, int, float, bool)) else x for x in stdins]
    stdins = [x if isinstance(x, str) else json.dumps(x) for x in stdins]
    stdouts = [x if isinstance(x, str) else json.dumps(x) for x in stdouts]
    if not stdins or not stdouts:
        rec["defects"].append("no_test_pairs")
        return rec

    # 运行时形态: 与 load_split(truncate=True) / run_one 一致。truncate_test_code 在本数据上
    # 只整对挑选用例, **不做字节截断** (全部 train/val/test 题都有 ≤4096 字节的小用例, 2026-12-01 实测)。
    try:
        rt_tc = _json.loads(truncate_test_code(item["test_code"])) if isinstance(item["test_code"], str) \
            else _json.loads(truncate_test_code(_json.dumps(item["test_code"])))
        t_in = (rt_tc or {}).get("stdin") or []
        t_out = (rt_tc or {}).get("stdout") or []
    except Exception as e:
        rec["defects"].append(f"truncate_failed:{e!r}")
        t_in, t_out = stdins, stdouts
    n = min(len(t_in), len(t_out))
    rec["n_pairs_raw"], rec["n_pairs"] = min(len(stdins), len(stdouts)), n
    if n == 0:
        rec["defects"].append("no_test_pairs")
        return rec
    if len(t_in) != len(t_out):
        rec["defects"].append(f"pair_count_mismatch({len(t_in)}/{len(t_out)})")

    q = item.get("question") or ""
    rt = route(stdins[0], q, item.get("starter_code") or "")
    rt_run = route(t_in[0], q, item.get("starter_code") or "")
    rec.update({"task_type": rt["task_type"], "entry": rt["entry"],
                "route_evidence": rt["route_evidence"],
                "question_sig": list(rt["question_sig"]),
                "starter_sig": list(rt["starter_sig"])})
    rec["defects"].extend(rt.get("tags") or [])
    if rt_run["task_type"] != rt["task_type"]:
        rec["defects"].append("truncate_changes_route")

    sol = item.get("raw_solution") or ""
    if not sol.strip():
        rec["defects"].append("no_raw_solution")
        return rec

    is_cls = rt["task_type"] == "fncall_cls"
    rec["parse_errors"] = 0
    passed, fails = _check_with(sol, rec, t_in, t_out, rt, n, is_cls)
    rec["oracle_pass"], rec["fail_examples"] = passed, fails
    rec["oracle_pass_rate"] = round(passed / n, 4)
    if passed < n:
        rec["defects"].append("oracle_not_full_pass")

    if passed < n and rt["task_type"] == "stdin":
        # 区分两种"参考解没跑起来":
        #   reference_never_runs — 模块层没有任何执行语句 (上游保存缺陷, 解法本身不可复现)
        #   entry_guard_full_pass — 加上题面声明入口的调用后全过 ⟹ evaluator/题面契约问题,
        #                           不是"参考解错了"
        # 两种情况都不改变 oracle_not_full_pass 这个事实 tag。
        rec["reference_runs"] = _top_level_free(sol)
        rec["oracle_pass_noguard"] = passed
        guarded, entry = apply_entry_guard(sol)
        rec["entry_call"] = entry
        rec["oracle_pass_guarded"] = passed
        if not rec["reference_runs"] and entry:
            g_pass, _ = _check_with(guarded, dict(rec, parse_errors=0), t_in, t_out, rt, n, is_cls)
            rec["oracle_pass_guarded"] = g_pass
            if g_pass == n:
                rec["defects"].append("entry_guard_rescues")
                # 注意 (2026-12-01): 此 tag 只在"模块层从不执行 + 加题面入口调用后全过"时打,
                # 语义是"参考解保存形态缺入口调用", **不是**"题目坏"。evaluator 由模型代码实际
                # 执行判定, 参考解跑不起来不影响判分 (该题 raw_solution 不可用作正例夹具而已)。
                # 旧名 entry_guard_full_pass 极易被误读成 guarded_fail(~2456 道); P0-2 已改名。
        elif not rec["reference_runs"]:
            rec["defects"].append("reference_never_runs")
    if "oracle_not_full_pass" in rec["defects"] and rt["task_type"] == "stdin":
        # stdin 判分口径是 `_norm_stdout(got) == expected`: 两者**同时为空**即算 pass。
        # 任何模块 import 失败 / 顶层异常也打印空 stdout → 与空期望的用例假通过。
        # 判定: 把参考解替换成"什么都不做"的空程序, 只要它在某对**非空期望**上仍算 pass,
        # 这条用例就是"空输出即通过", 模型同样的空输出也会被计分。
        # (fn-call 路径无此问题: 返回值解析失败显式判 fail。)
        if _empty_program_passes(t_in, t_out, rt, n):
            rec["defects"].append("empty_expected_leniency")
        # 参考解自己崩了, 而题面声明的入口在 `if __name__ == '__main__':` 下调用时能全过
        # ⟹ 这是"题面给了入口、参考解没按入口调用"的保存形态问题, 不是题目/评测器坏。
        # (2026-12-01: 原先只在"模块层无任何执行"时才算, 漏了 5743 这类既有顶层 import
        #  又定义了未调用入口的题。修正后叫 entry_guard_rescues, 与上面的分支同义。)
        _g_code, _g_entry = apply_entry_guard(sol)
        if _g_entry:  # 题面声明了入口而未调用 → 只验证文档化的调用形态, 与模块层是否执行无关
            rec["oracle_pass_guarded"] = _check_with(_g_code, dict(rec, parse_errors=0),
                                                     t_in, t_out, rt, n, is_cls)[0]
            if rec["oracle_pass_guarded"] == n:
                rec["rescue_reason"] = "never_called" if not rec["reference_runs"] else "crashed_before_entry"
            if rec["oracle_pass_guarded"] == n and "entry_guard_rescues" not in rec["defects"]:
                rec["defects"].append("entry_guard_rescues")
    rec["defects"] = sorted(set(rec["defects"]))
    return rec


_STUB = "import sys\nsys.exit(0)\n"


def _empty_program_passes(stdins, stdouts, rt, n):
    """空程序 (exit 0, 无输出) 在这 n 对用例里是否被判 pass。

    调用方已限定 stdin 题 (fn-call 的 driver 对空实现会打印 ok:false)。
    """
    passed, _ = _check_with(_STUB, {"parse_errors": 0}, stdins, stdouts, rt, n,
                            rt["task_type"] == "fncall_cls")
    return passed > 0


def summarise(records):
    from collections import Counter
    tags = Counter(d for r in records for d in r["defects"])
    types = Counter(r.get("task_type") for r in records)
    bad = [r for r in records if r["defects"]]
    hard_bad = [r for r in records if "oracle_not_full_pass" in r["defects"]
                or "no_test_pairs" in r["defects"] or "test_code_not_json" in r["defects"]
                or any(d.endswith("ParseError") or d.endswith("ShapeError") for d in r["defects"])]
    return {"n": len(records), "by_type": dict(types.most_common()),
            "defect_tags": dict(tags.most_common()), "n_with_any_defect": len(bad),
            "n_task_invalid": len(hard_bad),
            "task_invalid_ids": sorted((r["id"] for r in hard_bad), key=int),
            "n_entry_guard_rescues": sum(1 for r in records if "entry_guard_rescues" in r["defects"]),
            "n_reference_never_runs": sum(1 for r in records if "reference_never_runs" in r["defects"]),
            "n_ambiguous_list_route": sum(1 for r in records if "ambiguous_list_route" in r["defects"])}


# --------------------------------------------------------------------------
# 回归夹具: 正例 = raw_solution (+ __main__ 守卫); 反例 = 删/坏一行的变异体
# --------------------------------------------------------------------------
_MUTATIONS = (
    ("const0", lambda src: re.sub(r"(?<!\d)([1-9])(?!\d)", "0", src, count=1)),
    ("or_true", lambda src: re.sub(r"\bif\s+([^\n:]+):", r"if (\1) or True:", src, count=1)),
    ("empty_main", lambda src: "__DUMMY__ = None\n"),
)


def make_fixture(it, rec=None):
    """为一道题生成正反例用例 (0 API)。返回 dict 或 None (不可做夹具的题)。"""
    rec = rec or check_item(it)
    if rec.get("oracle_pass_guarded", rec.get("oracle_pass", 0)) < rec.get("n_pairs", 1):
        return None  # 正例都不过 → 题目本身不可验证, 不入夹具
    # 正例必须用**加过守卫**的代码: 无守卫时模块层不执行, 任何输入都"通过"(空 stdout 被
    # 归一成空, 见 #28k), 正例就等于什么都没测到。guard 已被题面自身调用时 apply_entry_guard
    # 原样返回。
    base, guard = apply_entry_guard(it["raw_solution"])
    cases = []
    target = "stdin" if rec["task_type"] == "stdin" else "fncall"
    for name, fn in _MUTATIONS:
        mutated = fn(base)
        if mutated == base:
            continue
        cases.append({"name": name, "code": mutated, "expect": "fail", "route": target})
    return {"id": rec["id"], "task_type": rec["task_type"], "entry": rec["entry"],
            "cases": cases, "guard": guard,
            "positive": {"code": base, "guarded": bool(guard), "raw": it["raw_solution"],
                         "guarded_full_pass": rec.get("oracle_pass_guarded", rec.get("oracle_pass")) == rec["n_pairs"]}}


def run_fixture(item, fixture):
    """跑夹具: 正例必须全过, 每个反例必须至少一对待测失败。返回结果 dict。"""
    tc = json.loads(item["test_code"])
    in_, out_ = tc.get("stdin") or [], tc.get("stdout") or []
    from json2parquet_skillopt import truncate_test_code
    t = json.loads(truncate_test_code(item["test_code"]))
    in_, out_ = t.get("stdin") or in_, t.get("stdout") or out_
    n = min(len(in_), len(out_))
    rt = {"task_type": fixture["task_type"], "entry": fixture["entry"]}
    is_cls = rt["task_type"] == "fncall_cls"

    pos_pass, _ = _check_with(fixture["positive"]["code"], {"parse_errors": 0}, in_, out_, rt, n, is_cls)
    res = {"id": fixture["id"], "positive_pass": pos_pass, "n_pairs": n,
           "positive_ok": pos_pass == n, "negatives": []}
    for c in fixture["cases"]:
        p, _ = _check_with(c["code"], {"parse_errors": 0}, in_, out_, rt, n, is_cls)
        res["negatives"].append({"name": c["name"], "expected": c["expect"], "passed": p,
                                 "rejected": p < n})
    # harness_ok: harness 能区分"正例全过"与"至少一个反例被拒" —— 这是 evaluator 的健全性检查。
    # 不能用"所有反例都被拒": const0 / or_true 是语义无关的文本变异, 对大量题本来就是等价程序
    # (常量和分支不影响输出), 它们未被拒不代表 harness 坏。
    res["harness_ok"] = res["positive_ok"] and any(x["rejected"] for x in res["negatives"])
    res["fixture_ok"] = res["harness_ok"]
    return res
