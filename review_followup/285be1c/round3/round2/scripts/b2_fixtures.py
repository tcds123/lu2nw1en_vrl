"""B2: de-identified fixtures that exercise the four evaluators on the three route classes.

Routes under test (all executed inside the Stage 5 chroot jail, never on the host):
  - native_stdin   : skillopt.envs.appsplus.evaluator.evaluate (vendored copy in for_review/code/skillopt_core)
  - d5_production  : for_review/code/appsplus/tf_skill_optimizer_appsplus.py::_evaluate_d5 (the rule set that
                     produced the stored selection_eval scores; patches its subprocess call to run in jail)
  - oracle_route   : appsplus_eval_runner.evaluate = appsplus_contract_oracle.route + _evaluate_fn_call / stdin
  - eval_v2        : appsplus_eval_v2.evaluate_v2

Each fixture has an EXPECTED (route, hard) derived from the problem contract, written BEFORE running.

Problem contracts used for the loop are the same data shapes as the 21 selection questions:
  fncall-class : question starts with `class Solution:` + method signature; tests like {"stdin": ["[[1, 5, 2]]"], "stdout": ["[[False]]"]}
  fncall-def   : question starts with `def mix(s1, s2):`; tests like {"stdin": ["[\"a\", 2]"], "stdout": ["[\"x\"]"]}
  stdin        : question is a competitive-programming statement; tests are raw stdin strings.
"""
import ast
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "data/OpenCodeInstruct"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_evaluators():
    import isolated_eval as ie  # noqa
    # --- native (vendored) ---
    ev_path = os.path.join(REPO, "for_review/code/skillopt_core/envs/appsplus/evaluator.py")
    native = _load("vendor_skillopt_evaluator", ev_path)
    # --- D5 production harness (lazy import of tf_skill_optimizer_appsplus avoids skillopt package entirely) ---
    prod = _load("prod_tf_appsplus", os.path.join(REPO, "for_review/code/appsplus/tf_skill_optimizer_appsplus.py"))

    # helper: jailed subprocess.run with a compatible return object
    class _JailRun:
        def __init__(self, argv, capture_output=True, text=True, timeout=None, **kw):
            self._argv = list(argv)
            self._timeout = timeout or 6.0

        def run(self):
            argv = self._argv
            # forms: [sys.executable, code_path]  or [sys.executable, driver_path]
            script = None
            for tok in argv[1:]:
                if tok.endswith(".py") and os.path.exists(tok):
                    script = open(tok, encoding="utf-8").read()
                    stdin_dir = os.path.dirname(tok)
                    break
            if script is None:
                # -c code
                ci = argv.index("-c")
                script = argv[ci + 1]
                stdin_dir = None
            if stdin_dir is not None:
                # driver reads solution from its own dir via sys.path.insert(temp_dir)
                driver_name = os.path.basename(argv[-1])
                other = os.listdir(stdin_dir)
                files = {}
                for f in other:
                    if f.endswith(".py") and f != driver_name:
                        files[f] = open(os.path.join(stdin_dir, f), encoding="utf-8").read()
                files[driver_name] = script
                r = ie.run_fncall_case(files, driver_name, script, timeout=self._timeout)
            else:
                r = ie.run_stdin_case(script, "", timeout=self._timeout)
            return types.SimpleNamespace(
                returncode=r.get("returncode", 1) if r.get("ok") else (124 if r.get("status") == "timeout" else 1),
                stdout=r.get("stdout", ""), stderr=(r.get("stderr", "") + (f"\n[{r.get('status')}]" if not r.get("ok") else "")))

    class _RunProxy:
        realized = True

        def __init__(self, *a, **kw):
            self._inner = _JailRun(*a, **kw)

        def __enter__(self):
            return self._inner

        def __exit__(self, *a):
            return False

    def _jsubprocess_run(argv, **kw):
        timeout = kw.get("timeout")
        jr = _JailRun(argv, timeout=timeout)
        res = jr.run()
        if res.returncode == 124 and "timeout" in res.stderr and kv_has_timeout(kw):
            raise __import__("subprocess").TimeoutExpired(argv, timeout)
        return res

    def kv_has_timeout(kw):
        return kw.get("timeout") is not None

    # Patch D5's subprocess module object: replace subprocess.run usage via a proxy module
    proxy_sub = types.SimpleNamespace(run=_jsubprocess_run, TimeoutExpired=__import__("subprocess").TimeoutExpired,
                                      PIPE=-1, STDOUT=-2, DEVNULL=-3)
    orig_os_chdir = os.chdir

    def no_chdir(*a, **kw):  # native evaluator uses os.chdir inside a multiprocessing worker; we replace evaluate
        return None

    # ---------------- wrappers returning a common dict ----------------
    def native_eval(pred, tc):
        # own jailed replication of the frozen evaluator (same order, timeout, worker budget)
        code = native.extract_code(pred)
        if not code:
            return {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "error_type": "EmptyCode", "fail_reason": "EmptyCode: extraction failed", "code": ""}
        pairs = native.parse_test_pairs(tc)
        if not pairs:
            return {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "error_type": "NoTests", "fail_reason": "NoTests", "code": code}
        passed, first = 0, None
        for stdin, expected in pairs:
            r = ie.run_stdin_case(code, stdin, timeout=native.TIMEOUT_SECONDS)
            if not r["ok"]:
                first = first or (r.get("status") or "worker error")
                continue
            if r.get("returncode", 0) != 0:
                first = first or f"nonzero returncode={r.get('returncode')}"
                continue
            got = native._normalize_stdout(r.get("stdout", ""))
            want = native._normalize_stdout(expected)
            if got == want:
                passed += 1
            elif first is None:
                first = f"stdout mismatch:\n--- got ---\n{got[:400]}\n--- want ---\n{want[:400]}"
        pr = passed / len(pairs)
        hard = 1 if pr >= 1.0 else 0
        return {"hard": hard, "soft": pr, "pass_rate": pr, "error_type": "" if hard else "PartialFailure",
                "fail_reason": "" if hard else first, "code": code}

    def d5_eval(pred, tc, question):
        prod.subprocess = proxy_sub
        orig_tempdir = prod.tempfile.TemporaryDirectory
        r = prod._evaluate_d5(pred, tc, question)
        return dict(r)

    # --- oracle-driven runner (P0-2 runner_v2_contract_route), re-implemented here on top of the
    #     jailed adapters, mirroring appsplus_eval_runner.evaluate + oracle.route semantics ---
    runner_path = os.path.join(REPO, "for_review/code/appsplus/appsplus_eval_runner.py")
    oracle_path = os.path.join(REPO, "for_review/code/appsplus/appsplus_contract_oracle.py")
    oracle = _load("contract_oracle_mod", oracle_path)

    def runner_eval(pred, tc, question, starter=""):
        tt, ev = _runner_route(tc, question, starter)
        if tt == "stdin":
            r = prod.appsplus_evaluate(pred, tc) if False else native_eval(pred, tc)
        else:
            r = prod._evaluate_fn_call(pred, tc, question)
        out = {k: r.get(k) for k in ("hard", "soft", "pass_rate", "fail_reason", "error_type", "code")}
        out["route"] = tt
        return out

    def _runner_route(tc, question, starter=""):
        try:
            obj = json.loads(tc)
            si = (obj.get("stdin") or [""])[0]
        except Exception:
            return "stdin", "test_code_not_json"
        r = oracle.route(si, question or "", starter or "")
        return r["task_type"], r["route_evidence"]

    v2_path = os.path.join(REPO, "for_review/code/appsplus/appsplus_eval_v2.py")
    v2 = _load("eval_v2_mod", v2_path)
    # v2.evaluate_v2 forces truncate by default; we pass truncate=False with the already-truncated tc
    # and redirect its subprocess uses to the jail:
    def v2_eval(pred, tc, question, starter=""):
        v2.subprocess = proxy_sub
        r = v2.evaluate_v2(pred, tc, question, starter, truncate=False)
        return {k: r.get(k) for k in ("hard", "soft", "pass_rate", "fail_reason", "error_type", "route")}

    return {"native": native_eval, "d5": d5_eval, "runner_oracle": runner_eval, "v2": v2_eval,
            "d5_fallback": lambda pred, tc, q: prod.appsplus_evaluate(pred, tc) if False else None}


def _load_truncate():
    from json2parquet_skillopt import truncate_test_code
    return truncate_test_code


Q_CLASS = ("class Solution:\n    def longestPalindrome(self, s: str) -> str:\n"
           "        \"\"\"Given a string s, return the longest palindromic substring in s.\"\"\"\n\n"
           "class Solution:\n    def longestPalindrome(self, s: str) -> str:")
Q_DEF = ("def mix(s1, s2):\n    \"\"\"Given two strings, compute the contrast string.\"\"\"\n\n"
         "def mix(s1, s2):")
Q_STDIN = ("Write a program that reads an integer n and prints n+1.\n\n-----Input-----\nThe first line contains n.\n\n"
           "-----Output-----\nPrint n+1.\n\n-----Sample Input-----\n41\n\n-----Sample Output-----\n42")
Q_STDIN_LIST = ("Read n and a list of n integers from standard input and print their sum.\n\n-----Input-----\n"
                "The first line contains n. The second line contains n integers.\n\n-----Sample Output-----\n15")
Q_STDIN_CLS_TEXT = ("Given an array of integers nums, return the longest palindromic subsequence length.\n\n"
                    "-----Input-----\nThe first line contains the string s.\n\n-----Sample Input-----\n\bbabad\n")


def build_fixtures():
    T = _load_truncate()
    fx = []

    def add(fid, route_class, tc_pairs, question, starter, pred, exp_route_runner, exp_hard, note):
        # sanity: expected runner route is defined by the problem (signature + list literal args),
        # independent of any evaluator output.
        pass
        # upstream storage: raw JSON-rendered arguments (json.dumps of the args list as text),
        # exactly as data_with_id.json does for fn-call items.
        def _render(a):
            # mimic data_with_id storage: Python str() of the element (as truncate/parse_test_pairs do)
            return str(a)
        # upstream storage: test_code = json.dumps({"stdin": [str(inp_i)], "stdout": [str(out_i)]})
        # where inp_i/out_i are the per-case elements from data_with_id (inputs[i], outputs[i]).
        # For fn-call: inputs[i] = [arg values...], outputs[i] = [[value]] or [value].
        raw_tc = json.dumps({"stdin": [a for a, _ in tc_pairs], "stdout": [b for _, b in tc_pairs]}, ensure_ascii=False)
        # NOTE: truncate_test_code SORTS pairs by size -> case order after truncate is not input order.
        # For fixtures with multi-case string args "" vs "babad" the short one comes first.
        rt_tc = T(raw_tc)
        fx.append({"id": fid, "route_class": route_class, "question": question, "starter_code": starter,
                   "pred": pred, "test_code_runtime": rt_tc, "exp_runner_route": exp_route_runner,
                   "exp_hard_by_evaluator": exp_hard, "note": note})

    # ---- class-method problems (data_with_id storage: inputs [[args...]], outputs [[value]]) ----
    # data_with_id storage: inputs[i] is the arg list (strings stored json-quoted), outputs[i] = [value]
    # data_with_id storage: inputs[i] = [arg...] (string args json-quoted), outputs[i] = [value]
    tc_cls = [(str(['"babad"']), str(['"bab"'])), (str(['"cbbd"']), str(['"bb"']))]
    add("cls_correct_lp", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nclass Solution:\n    def longestPalindrome(self, s):\n        best=''\n        for i in range(len(s)):\n            for j in range(i,len(s)):\n                w=s[i:j+1]\n                if w==w[::-1] and len(w)>len(best): best=w\n        return best\n```",
        "fncall_cls", {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 1}, "correct class method, 2 cases: D5 harness json.loads(output) breaks on the 2nd JSON line -> multi-case fn-call always fails; v2 parses last line -> 1")
    add("cls_wrong_algorithm", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nclass Solution:\n    def longestPalindrome(self, s):\n        return s[0]\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "right entry, wrong algorithm")
    add("cls_stdin_program_no_class", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nimport sys\nprint('x')\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "stdin-style program, no Solution: entry error -> fail everywhere")
    add("cls_stdin_program_that_prints_correct", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nimport sys\ns=sys.stdin.read(); print('bab' if 'babad' in s else 'bb')\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "stdin-style program printing the right-looking answer: still no callable Solution -> 0")
    add("cls_wrong_method_name", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nclass Solution:\n    def longestPalindromic(self, s):\n        return 'bab'\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "method name differs from the contract -> must not pass")
    add("cls_single_list_arg", "fncall_class", [("[[1, 5, 2]]", "[False]")], Q_CLASS.replace("longestPalindrome(self, s: str) -> str", "PredictTheWinner(self, nums: List[int]) -> bool"), "",
        "```python\nclass Solution:\n    def PredictTheWinner(self, nums):\n        return len(nums)==4\n```", "fncall_cls",
        {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "single list arg [1,5,2] -> False passes")
    add("cls_single_list_arg_wrong", "fncall_class", [("[[1, 5, 2]]", "[False]")], Q_CLASS.replace("longestPalindrome(self, s: str) -> str", "PredictTheWinner(self, nums: List[int]) -> bool"), "",
        "```python\nclass Solution:\n    def PredictTheWinner(self, nums):\n        return True\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "single list arg -> wrong bool")
    add("cls_bool_vs_int", "fncall_class", [("[1]", "[True]")], Q_CLASS.replace("longestPalindrome(self, s: str) -> str", "isSub(self, s: str) -> bool"), "",
        "```python\nclass Solution:\n    def isSub(self, s):\n        return 1\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 1}, "returns int 1 for bool True: d5/oracle reject (type-aware), v2 accepts (bool==int)")
    add("cls_bool_truthy_v2", "fncall_class", [("[1]", "[True]")], Q_CLASS.replace("longestPalindrome(self, s: str) -> str", "isSub(self, s: str) -> bool"), "",
        "```python\nclass Solution:\n    def isSub(self, s):\n        return 'yes'\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "string 'yes' for bool True -> rejected everywhere")
    add("cls_output_pollution", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nclass Solution:\n    def longestPalindrome(self, s):\n        print('debug line')\n        return 'bab' if s=='babad' else 'bb'\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 1}, "function prints debug line: d5 json.loads whole stdout fails; v2 parses last JSON line -> 1")
    add("cls_top_level_print", "fncall_class", tc_cls, Q_CLASS, "",
        "```python\nclass Solution:\n    def longestPalindrome(self, s):\n        return 'bab' if s=='babad' else 'bb'\nprint('yo')\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 1}, "top-level print at import 'yo' then JSON lines; d5 fails on multi-line output; v2 parses last JSON line -> 1")
    add("cls_nested_grid_arg", "fncall_class", [('[ [ ["\\"1\\"", "\\"1\\""], ["\\"0\\"", "\\"0\\""] ] ]', "[2]")],
        "class Solution:\n    def f(self, grid: List[List[str]]) -> int:\n        \"\"\"x\"\"\"\n\nclass Solution:\n    def f(self, grid: List[List[str]]) -> int:", "",
        "```python\nclass Solution:\n    def f(self, grid):\n        return len(grid)\n```", "fncall_cls", {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "nested list arg (grid of strings)")
    add("cls_two_positional_args", "fncall_class", [("[3, 7]", "[28]")], "class Solution:\n    def uniquePaths(self, m: int, n: int) -> int:\n        \"\"\"x\"\"\"\n\nclass Solution:\n    def uniquePaths(self, m: int, n: int) -> int:", "",
        "```python\nclass Solution:\n    def uniquePaths(self, m, n):\n        return 0\n```", "fncall_cls",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "two positional args, algorithm wrong -> 0")
    add("cls_two_positional_args_right", "fncall_class", [("[3, 7]", "[28]")], "class Solution:\n    def uniquePaths(self, m: int, n: int) -> int:\n        \"\"\"x\"\"\"\n\nclass Solution:\n    def uniquePaths(self, m: int, n: int) -> int:", "",
        "```python\nfrom math import comb\nclass Solution:\n    def uniquePaths(self, m, n):\n        return comb(m+n-2, m-1)\n```", "fncall_cls",
        {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "two positional args, right")
    add("cls_empty_list_input", "fncall_class", [("[[]]", "[0]")], "class Solution:\n    def g(self, a: List[int]) -> int:\n        \"\"\"x\"\"\"\n\nclass Solution:\n    def g(self, a: List[int]) -> int:", "",
        "```python\nclass Solution:\n    def g(self, a):\n        return len(a)\n```", "fncall_cls", {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "empty list arg")

    # ---- standalone-function problems ----
    tc_def = [('["\\"aaabb\\"", 2]', '["\\"ab\\""]')]
    add("def_correct_alg", "fncall_def", tc_def, Q_DEF, "",
        "```python\ndef mix(s1, s2):\n    return s1[s2:s2+2]\n```", "fncall_def",
        {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "right entry, right answer")
    add("def_wrong_algorithm", "fncall_def", tc_def, Q_DEF, "",
        "```python\ndef mix(s1, s2):\n    return 'x'\n```", "fncall_def",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "right entry, wrong algorithm")
    add("def_stdin_program", "fncall_def", tc_def, Q_DEF, "",
        "```python\nimport sys\nprint('ab')\n```", "fncall_def",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "stdin program: no function -> fail everywhere")
    add("def_quoted_string_arg", "fncall_def", [('["\\"12\\"", 2]', "[False]")], Q_DEF, "",
        "```python\ndef mix(s1, s2):\n    return False\n```", "fncall_def",
        {"native": 0, "d5": 1, "runner_oracle": 1, "v2": 1}, "json-quoted string arg coerced")

    # ---- plain stdin problems ----
    tc_stdin = [("41", "42")]
    add("stdin_correct", "stdin", tc_stdin, Q_STDIN, "", "```python\nimport sys\nprint(int(sys.stdin.readline())+1)\n```", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "plain stdin correct")
    add("stdin_wrong_algo", "stdin", tc_stdin, Q_STDIN, "", "```python\nimport sys\nprint(int(sys.stdin.readline()))\n```", "stdin",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "plain stdin wrong")
    add("stdin_prints_class_style", "stdin", tc_stdin, Q_STDIN_CLS_TEXT, "",
        "```python\nimport sys\nclass Solution:\n    def foo(self, x): return x+1\nprint(int(sys.stdin.readline())+1)\n```", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "class defined but program reads stdin: still plain stdin pass")
    add("stdin_single_list_literal", "stdin", [("[1, 2, 3]", "6")], Q_STDIN_LIST, "",
        "```python\nimport sys, ast\nprint(sum(ast.literal_eval(sys.stdin.read().strip())))\n```", "stdin",
        {"native": 1, "d5": 0, "runner_oracle": 1, "v2": 1}, "single list-literal stdin (no def in question): D5 misroutes to fn-call and fails; oracle/v2 route stdin")
    add("stdin_empty_expected_empty_output", "stdin", [("", "")], Q_STDIN_LIST, "",
        "```python\nimport sys\nprint('oops', file=sys.stderr)\n```", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "expected '' and program prints nothing -> pass; stderr ignored")
    add("stdin_output_pollution_stdout", "stdin", tc_stdin, Q_STDIN, "",
        "```python\nimport sys\nprint('debug')\nprint(int(sys.stdin.readline())+1)\n```", "stdin",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "stray debug print in stdout breaks stdin comparison")
    add("stdin_timeout", "stdin", [("41", "42")], Q_STDIN, "",
        "```python\nwhile True:\n    pass\n```", "stdin",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "timeout")
    add("extraction_failure", "stdin", tc_stdin, Q_STDIN, "", "", "stdin",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "empty prediction -> EmptyCode")
    add("extraction_plain_no_fence", "stdin", tc_stdin, Q_STDIN, "", "import sys\nprint(int(sys.stdin.readline())+1)", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "no code fence: whole text is code")
    add("extraction_two_blocks_first", "stdin", tc_stdin, Q_STDIN, "",
        "```python\nprint(0)\n```\nthen\n```python\nimport sys\nprint(int(sys.stdin.readline())+1)\n```", "stdin",
        {"native": 0, "d5": 0, "runner_oracle": 0, "v2": 0}, "first code block extracted (wrong answer)")
    add("stdin_multiline_tokens", "stdin", [("3\n1 2 3", "6")], Q_STDIN_LIST, "",
        "```python\nimport sys\nn=int(sys.stdin.readline())\nprint(sum(map(int,sys.stdin.readline().split())))\n```", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "ordinary stdin multi-line")
    add("stdin_readall_trailing_ws", "stdin", [("3\n1 2 3\n", "6\n")], Q_STDIN_LIST, "",
        "```python\nimport sys\nd=sys.stdin.read().split()\nn=int(d[0]);print(sum(map(int,d[1:1+n])))\n```", "stdin",
        {"native": 1, "d5": 1, "runner_oracle": 1, "v2": 1}, "trailing whitespace normalization both sides")
    return fx


def run_fixtures(evaluators, fx):
    out = []
    for f in fx:
        res = {}
        for name, fn in evaluators.items():
            if name in ("d5_fallback",):
                continue
            try:
                if name == "native":
                    r = fn(f["pred"], f["test_code_runtime"])
                elif name == "d5":
                    r = fn(f["pred"], f["test_code_runtime"], f["question"])
                else:
                    r = fn(f["pred"], f["test_code_runtime"], f["question"], f.get("starter_code", ""))
                res[name] = {"hard": r.get("hard"), "route": r.get("route"), "error_type": r.get("error_type"),
                             "fail_reason": (r.get("fail_reason") or "")[:160]}
            except Exception as e:  # noqa
                res[name] = {"error": repr(e)[:300]}
        out.append({"id": f["id"], "route_class": f["route_class"], "expected_runner_route": f["exp_runner_route"],
                    "expected_hard": f["exp_hard_by_evaluator"], "note": f["note"], "results": res})
    return out


def main():
    if not os.path.exists("/usr/sbin/chroot"):
        raise SystemExit("jail required")
    evs = load_evaluators()
    fx = build_fixtures()
    res = run_fixtures(evs, fx)
    mism = []
    for r in res:
        for name, exp in r["expected_hard"].items():
            if exp is None:
                continue
            got = r["results"][name].get("hard")
            if got != exp:
                mism.append({"id": r["id"], "evaluator": name, "expected": exp, "got": got})
        rr = r["results"].get("runner_oracle", {})
        if rr.get("route") is not None and rr.get("route") != r["expected_runner_route"]:
            mism.append({"id": r["id"], "evaluator": "runner_oracle/route", "expected": r["expected_runner_route"], "got": rr.get("route")})
    print(json.dumps({"n_fixtures": len(res), "mismatches": mism, "fixtures": res}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
