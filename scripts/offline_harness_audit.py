#!/usr/bin/env python3
"""Offline protocol audit of the non-stdin harness items in APPS-Plus Test2765.

0 API calls. Pure local evaluation inside the same chroot jail used by the
production evaluator (stage5_os_sandbox.evaluate_isolated).

For every Test2765 item that is NOT a canonical `def <name>():` stdin/stdout
problem (class-Solution LeetCode-style items, function-signature items) we
record: how the official harness feeds stdin (str(list) of the nested JSON),
what the reference solution does under that harness, and (for the responses
already stored in the formal journals / weekend journals) which candidate
programs would pass under a *function-call harness* that calls the method /
function with the decoded argument list and compares repr() of the return
value with the expected stdout.

Output: outputs/offline_20261228_appsplus/harness_audit/<item>.json (compact)
        + harness_audit/summary.json
"""
import ast
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
sys.path.insert(0, str(ROOT / 'scripts'))
import stage5_os_sandbox as S  # noqa: E402

OUT = ROOT / 'outputs/offline_20261228_appsplus/harness_audit'
ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'


def shape(item):
    q = item['question'].lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


FN_CALL = r'''
def _stage5_inner():
    import collections, bisect, heapq, itertools, functools, math, sys, re, string, random, operator, typing
    _NS = globals()
    _t = typing
    for _n in ('List','Dict','Set','Tuple','Optional','Union','Any','Deque','DefaultDict','Counter','Iterable','Iterator','Sequence','Callable','Hashable','Mapping','MutableMapping','TypeVar','Generic','FrozenSet','OrderedDict','Text','Type','Final','Literal','Protocol','ClassVar','NoReturn'):
        if hasattr(typing, _n): _NS[_n] = getattr(typing, _n)
    def _run(*a, **k):
        args = _stage5_args
        want = _stage5_want
        nm = _stage5_name
        fn = None
        if _stage5_kind == 'class_solution':
            sol = _NS.get('Solution')
            if sol is None:
                raise SystemExit(3)
            fn = getattr(sol(), nm)
        else:
            fn = _NS.get(nm)
            if fn is None:
                raise SystemExit(3)
        try:
            res = fn(*args)
        except TypeError:
            res = fn(*args, **k)
        return res
    try:
        _res = _run()
        _txt = repr(_res)
        _cands = [_txt]
        _cands.append(repr([_res]))
        if isinstance(_res, str):
            _cands.append(json.dumps([_res]))
        if isinstance(_res, float) and _res.is_integer():
            _cands.append(repr(int(_res)))
            _cands.append(repr([int(_res)]))
        if isinstance(_res, list):
            _cands.append(repr([_res]))
            try:
                _flat = [y for x in _res for y in x]
                _cands.append(repr(_flat))
            except Exception:
                pass
        for _c in _cands:
            if _c.strip() == _stage5_want.strip():
                _txt = _c
                break
        sys.stdout.write(_txt)
    except RecursionError:
        sys.setrecursionlimit(100000)
        _res = _run()
        sys.stdout.write(repr(_res))

_stage5_inner()
'''


def decode_args(stdin_str):
    """Decode the harness arg payload: the production feed is str(list-of-lists)."""
    try:
        obj = ast.literal_eval(stdin_str)
    except Exception:
        return None
    if not isinstance(obj, list):
        return None
    try:
        obj2 = json.loads(stdin_str)
    except Exception:
        obj2 = None
    # tokens that are JSON strings were double-encoded (e.g. '"@.a.#"'); unquote them
    return obj2 if obj2 is not None else obj


def _unquote(x):
    if isinstance(x, list):
        return [_unquote(y) for y in x]
    if isinstance(x, str) and len(x) >= 2 and x[0] == '"' and x[-1] == '"':
        try:
            v = json.loads(x)
            if isinstance(v, str):
                return v
        except Exception:
            pass
    return x


METHOD_RE = re.compile(r'class\s+Solution\s*[:(]')


def method_name(question):
    q = question
    m = re.search(r'class\s+Solution\s*[:(].*?\bdef\s+([A-Za-z_]\w*)\s*\(', q, re.S)
    if m:
        return m.group(1)
    m = re.match(r'\s*def\s+([A-Za-z_]\w*)\s*\(', q)
    return m.group(1) if m else None


_SANDBOX_CACHE = {}


def run_jail(code, stdin, timeout=10.0):
    jail = S.DEFAULT_JAIL
    if jail not in _SANDBOX_CACHE:
        S._ensure_nonet_so(jail)
        _SANDBOX_CACHE[jail] = True
    import os, subprocess
    name = f's6_{os.getpid()}_{time.monotonic_ns()}.py'
    host = Path(jail) / 'tmp' / name
    host.write_text('import sys\n' + code)
    os.chmod(host, 0o644)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp'}
    try:
        proc = subprocess.run([S.CHROOT, f'--userspec={S.NOBODY}', str(jail), '/usr/bin/python3', f'/tmp/{name}'],
                              input=stdin, capture_output=True, text=True, timeout=timeout, cwd='/', env=env)
        return proc.returncode, proc.stdout, proc.stderr[-500:]
    except subprocess.TimeoutExpired:
        return None, '', 'timeout'
    finally:
        try:
            host.unlink()
        except OSError:
            pass


def module_of(n):
    return 'collections' if n in ('deque', 'Counter', 'defaultdict', 'OrderedDict') else ('math' if n in ('ceil', 'log', 'gcd', 'sqrt', 'floor', 'comb', 'factorial', 'inf', 'isqrt', 'prod', 'lcm') else ('typing' if n[0].isupper() and n not in ('Counter',) else n))


def fn_call_eval(text, test_code, kind, name, timeout=8.0):
    """Run a candidate under the function-call harness. Returns dict with pass counts."""
    code = S.extract_code(text)
    if not code:
        return {'fn_pass': 0, 'fn_total': 0, 'fn_hard': 0, 'fn_err': 'empty'}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {'fn_pass': 0, 'fn_total': 0, 'fn_hard': 0, 'fn_err': f'syntax:{e.msg}'}
    obj = json.loads(test_code)
    stdins = obj.get('stdin') or []
    stdouts = obj.get('stdout') or []
    n = min(len(stdins), len(stdouts))
    passed = 0
    first_err = ''
    for i in range(n):
        args = decode_args(str(stdins[i]))
        if args is None:
            first_err = first_err or 'undecodable_args'
            continue
        want = str(stdouts[i]).strip()
        variants = [args] if _unquote(args) == args else [args, _unquote(args)]
        for variant in variants:
            head_typing = '\n'.join(f'{n} = __import__("{module_of(n)}").{n}' for n in (
                'List', 'Dict', 'Set', 'Tuple', 'Optional', 'Union', 'Any', 'Deque', 'DefaultDict', 'Counter',
                'Iterable', 'Iterator', 'Sequence', 'Callable', 'Hashable', 'Mapping', 'MutableMapping',
                'TypeVar', 'Generic', 'FrozenSet', 'OrderedDict', 'Text', 'Type', 'Final', 'Literal',
                'Protocol', 'ClassVar', 'NoReturn', 'json', 'collections', 'heapq', 'math', 'itertools', 'functools', 'bisect', 'deque', 'Counter', 'defaultdict', 'OrderedDict', 'ceil', 'log', 'gcd', 'sqrt', 'floor', 'comb', 'inf', 'isqrt', 'lcm') if hasattr(__import__(module_of(n)), n)) + '\n'
            head = (f'_stage5_args = {variant!r}\n_stage5_want = {want!r}\n'
                    f'_stage5_kind = {kind!r}\n_stage5_name = {name!r}\n')
            rc, out, err = run_jail(head_typing + code + '\n' + head + FN_CALL, '', timeout=timeout)
            if rc == 0 and S.normalize_stdout(out) == S.normalize_stdout(want):
                passed += 1
                break
            if not first_err:
                first_err = (err or '').strip().splitlines()[-1][:160] if err.strip() else f'rc={rc}:{out[:120]!r}!={want[:120]!r}'
        if variant is args and _unquote(args) == args:
            break
    return {'fn_pass': passed, 'fn_total': n, 'fn_hard': int(n > 0 and passed == n), 'fn_err': '' if passed == n else first_err}


def audit_item(item):
    kind = shape(item)
    qid = str(item['id'])
    tc = item['test_code']
    obj = json.loads(tc)
    stdins = obj.get('stdin') or []
    stdouts = obj.get('stdout') or []
    name = method_name(item['question'])
    rec = {'qid': qid, 'kind': kind, 'name': name, 'n_cases': len(stdins),
           'question_head': item['question'][:200].replace('\n', '\\n')}
    # 1) reference solution under official harness (raw, as the item stores it)
    o = S.evaluate_isolated(item['raw_solution'], tc)
    rec['ref_official'] = {'hard': o.hard, 'pass_rate': o.pass_rate, 'err': (o.fail_reason or '')[:160]}
    # 2) reference solution under function-call harness
    f = fn_call_eval(item['raw_solution'], tc, kind, name)
    rec['ref_fncall'] = f
    # does the raw stdin payload look like python-literal args (not free text)?
    rec['stdin_head'] = str(stdins[0])[:120] if stdins else ''
    rec['stdout_head'] = str(stdouts[0])[:120] if stdouts else ''
    return rec


def main():
    items = json.loads(ITEMS.read_text())
    targets = [it for it in items if shape(it) != 'stdin']
    print('non-stdin items:', len(targets), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=48) as ex:
        for i, r in enumerate(ex.map(audit_item, targets, chunksize=2)):
            recs.append(r)
            (OUT / f"{r['qid']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
            if i % 25 == 0:
                print(i, round(time.time() - t0, 1), flush=True)
    from collections import Counter
    c = Counter(r['kind'] for r in recs)
    ref_off = Counter((r['kind'], r['ref_official']['hard']) for r in recs)
    ref_fn = Counter((r['kind'], r['ref_fncall']['fn_hard']) for r in recs)
    print(c, ref_off, ref_fn)
    (OUT / 'summary.json').write_text(json.dumps({
        'n': len(recs), 'kinds': c, 'ref_official_hard': {f'{k[0]}|{k[1]}': v for k, v in ref_off.items()},
        'ref_fncall_hard': {f'{k[0]}|{k[1]}': v for k, v in ref_fn.items()},
        'wall_s': time.time() - t0}, indent=1))


if __name__ == '__main__':
    main()
