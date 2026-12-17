# Exact evaluator definitions extracted by export_fixture_sources.py; not a runnable optimizer.

_D5_FN_HARNESS_PRE = r'''
import json as _J
def _d5_is_num(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool)
def _d5_values_equal(got, exp):
    if isinstance(got,bool) and isinstance(exp,bool):
        return got == exp
    if isinstance(got,bool) or isinstance(exp,bool):
        return False
    if _d5_is_num(got) and _d5_is_num(exp):
        return got == exp
    if isinstance(got,(list,tuple)) and isinstance(exp,(list,tuple)):
        if len(got) != len(exp): return False
        return all(_d5_values_equal(a,b) for a,b in zip(got,exp))
    return got == exp
def _d5_normalize_strict(v):
    if isinstance(v,list):
        return tuple(_d5_normalize_strict(x) for x in v)
    return v
'''

_D5_TIMEOUT_PER_PAIR = 6.0

def _d5_extract_sig(question: str):
    """从题面抽 (is_class, fn_name, nparam)。nparam 仅 advisory (3812 *args 等变参会失配,
    调用绑定按 fn_name + 全 stdin 元素做 positional args, 不用 nparam)。抽不到 → (None,None,None)。"""
    # 优先 class Solution 方法签名
    m = re.search(r"def\s+(\w+)\s*\(self\s*,?\s*(.*?)\)\s*(?:->\s*([\w\[\], ]+))?", question)
    if m:
        params = [p.strip().split(":")[0].strip() for p in m.group(2).split(",") if p.strip()]
        return True, m.group(1), len(params)
    # 退化: 独立函数
    m2 = re.search(r"\bdef\s+(\w+)\s*\((.*?)\)\s*(?:->\s*([\w\[\], ]+))?", question)
    if m2:
        raw = m2.group(2).strip()
        if raw == "" or raw == "self":
            return False, m2.group(1), 0
        params = [p.strip().split(":")[0].strip() for p in raw.split(",") if p.strip() and p.strip() != "self"]
        return False, m2.group(1), len(params)
    return None, None, None

def _d5_coerce_arg(val):
    """stdin 元素 (参数) 强制类型: 带引号字符串字面量 → json.loads; bare true/false/null;
    list 递归; 其余原样。"""
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            try:
                return json.loads(s)
            except Exception:
                return s[1:-1]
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
        return [_d5_coerce_arg(x) for x in val]
    return val

def _d5_build_call(is_class, fn_name, args):
    args_repr = ", ".join(repr(a) for a in args)
    if is_class:
        return f"sol = Solution(); got = sol.{fn_name}({args_repr})"
    return f"got = {fn_name}({args_repr})"

def _evaluate_fn_call(prediction_text: str, test_code: str, question: str) -> dict:
    """D5 function-call harness。返回与 SkillOpt evaluate() 同契约:
      {hard, soft, pass_rate, fail_reason, error_type, code}。
    检测零误报 (CHECK3): stdin[0] 经 ast.literal_eval 是 list 才进本函数。

    闸 3 (per-pair 子进程隔离): 镜像 SkillOpt _unsafe_exec_worker —— solution.py 写一次,
      每对独立 subprocess.run(python3, timeout=6s/pair), 一对崩溃/超时 continue 不连累其他对,
      每对独立解释器 (无全局状态泄漏: sol=Solution() 仅在该进程内)。nparam advisory 不参与绑定。
    """
    code = _skillopt_extract_code(prediction_text)
    if not code:
        return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                "fail_reason": "EmptyCode: extraction failed", "error_type": "EmptyCode", "code": ""}

    try:
        obj = json.loads(test_code)
    except Exception:
        return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                "fail_reason": "NoTests: test_code not JSON", "error_type": "NoTests", "code": code}

    is_class, fn_name, _nparam = _d5_extract_sig(question)
    if fn_name is None:
        # 闸 1B: NO_SIG 显式标记, 不静默当普通算法失败 (否则污染归因)。
        return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                "fail_reason": "no_signature: extract_sig failed on question",
                "error_type": "NoSignature", "code": code}

    stdins = obj.get("stdin") or []
    stdouts = obj.get("stdout") or []
    n_pairs = min(len(stdins), len(stdouts))
    if n_pairs == 0:
        return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                "fail_reason": "NoTests: zero pairs after ast recovery", "error_type": "NoTests", "code": code}

    # 解析所有对 (在父进程做一次; 单对解析失败 → 显式错误契约, 不静默退 stdin)。
    pairs = []
    for i in range(n_pairs):
        try:
            raw_args = ast.literal_eval(stdins[i])
        except Exception as e:
            return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                    "fail_reason": f"stdin parse failed at pair {i}: {e!r}",
                    "error_type": "StdinParseError", "code": code}
        if not isinstance(raw_args, list):
            return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                    "fail_reason": f"stdin[{i}] not list after ast: {type(raw_args).__name__}",
                    "error_type": "StdinShapeError", "code": code}
        args = [_d5_coerce_arg(a) for a in raw_args]
        try:
            raw_out = ast.literal_eval(stdouts[i])
        except Exception as e:
            return {"hard": 0, "soft": 0.0, "pass_rate": -3.0,
                    "fail_reason": f"stdout parse failed at pair {i}: {e!r}",
                    "error_type": "StdoutParseError", "code": code}
        if isinstance(raw_out, list) and len(raw_out) == 1:
            expected = _d5_coerce_arg(raw_out[0])
        else:
            expected = _d5_coerce_arg(raw_out)
        pairs.append((args, expected))

    prelude = ("from typing import List, Dict, Set, Tuple, Optional\n"
               "import heapq\nfrom collections import deque, defaultdict, Counter\n")
    solution_src = prelude + "\n" + code + "\n"

    # per-pair 执行: 每对写一个 driver (import solution 文件 → 调用 → 比较), 独立子进程跑。
    passed = 0
    first_failure = None
    with tempfile.TemporaryDirectory() as temp_dir:
        sol_path = os.path.join(temp_dir, "_d5_solution.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(solution_src)
        for idx, (args, expected) in enumerate(pairs):
            call = _d5_build_call(is_class, fn_name, args)
            # from _d5_solution import * 把 Solution 类 / 顶层函数名拉进 driver 全局命名空间
            # (raw_solution 不定义 __all__, 故所有非下划线名都导入 —— Solution 和 fn_name 都在内)。
            driver = (
                _D5_FN_HARNESS_PRE
                + f"import sys as _S; _S.path.insert(0, {temp_dir!r})\n"
                + "from _d5_solution import *  # noqa: F401,F403  (Solution 类 + fn_name 进命名空间)\n"
                + call + "\n"
                + "exp = " + repr(expected) + "\n"
                + "ok = _d5_values_equal(_d5_normalize_strict(got), _d5_normalize_strict(exp))\n"
                + "print(_J.dumps({'ok': bool(ok), 'got_repr': repr(got), 'exp_repr': repr(exp)}))\n"
            )
            driver_path = os.path.join(temp_dir, f"_d5_pair_{idx}.py")
            with open(driver_path, "w", encoding="utf-8") as f:
                f.write(driver)
            try:
                r = subprocess.run(
                    [sys.executable, driver_path],
                    capture_output=True, text=True,
                    timeout=_D5_TIMEOUT_PER_PAIR,
                )
            except subprocess.TimeoutExpired:
                if not first_failure:
                    first_failure = "Timeout"
                continue
            if r.returncode != 0:
                if not first_failure:
                    first_failure = f"RuntimeError: {r.stderr.strip()[-200:]}"
                continue
            ok = None
            j = None
            line_out = r.stdout.strip()
            try:
                j = json.loads(line_out)
                ok = bool(j.get("ok"))
            except Exception:
                pass
            if ok is True:
                passed += 1
            elif ok is False and j is not None:
                if not first_failure:
                    first_failure = (f"mismatch: got={j.get('got_repr','')[:80]} "
                                     f"exp={j.get('exp_repr','')[:80]}")
            else:
                if not first_failure:
                    first_failure = f"no parseable output: {line_out[:120]}"

    total = n_pairs
    pr = passed / total
    hard = 1 if pr >= 1.0 else 0
    fail_reason = "" if hard else (first_failure or "Some tests failed")
    return {"hard": hard, "soft": pr, "pass_rate": pr,
            "fail_reason": fail_reason[:500], "error_type": "" if hard else "PartialFailure", "code": code}

def _evaluate_d5(prediction_text: str, test_code: str, question: str) -> dict:
    """D5 分派: 检测 fn-call 模式 (截断后 stdin[0] 是 stringified list, 经 ast.literal_eval
    恢复为 list) → 走 function-call harness; 否则原样走 SkillOpt appsplus_evaluate (stdin)。
    保持同契约。检测零误报 (CHECK3: 2474 道 stdin 题 0 误判为 list)。"""
    try:
        obj = json.loads(test_code)
        si = obj.get("stdin") or [None]
        if si[0] is not None:
            try:
                v = ast.literal_eval(si[0])
                if isinstance(v, list):
                    return _evaluate_fn_call(prediction_text, test_code, question)
            except Exception as e:
                # 诊断日志 (用户要求): 解析失败不静默。这里是模式判定层的失败 ——
                # stdin[0] 既非合法 Python 字面量, 几乎不是 fn-call (list 的 repr 总能 literal_eval),
                # 退回 stdin 路径由 SkillOpt 处理, 但留诊断避免悄悄走错路径。
                if os.environ.get("TF_D5_DEBUG"):
                    print(f"  [D5-debug] stdin[0] literal_eval failed ({e!r}), fallback to stdin path",
                          flush=True)
    except Exception:
        pass  # test_code 非 JSON → 交给原 evaluator (它会处理 NoTests 等)
    return appsplus_evaluate(prediction_text, test_code)
