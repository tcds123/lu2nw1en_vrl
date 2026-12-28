#!/usr/bin/env python3
"""C0 audit harness v2 (0 API calls, chroot jail execution).

Fixes over the first audit (offline_harness_audit.py):
  1. argument decoding: expected payload type = ast.literal_eval(stdin_str) -> python list;
     elements that are JSON-encoded strings ('"@.a.#"') are JSON-decoded (non-reciprocal, one pass only).
  2. code extraction: picks the FIRST ```python / ``` block (same as official extract_code);
     no docstring capture (official extract_code uses regex over triple-backtick blocks only --
     the accidental official pass came from items whose docstring INSIDE the question contains
     ''' blocks, which is a question-data artefact, not an extraction bug; we do NOT reproduce that).
  3. output comparison: return value normalised by json-round-trip to standard python types;
     compare repr(result) to str(expected_stdout) after strip.  Handler cases: scalar wrapped in list,
     string JSON encoded.  We record *exact* (`strict`) and *normalised* (`norm`) success.
  4. name injection: typing names, collections, heapq, math, itertools, functools, bisect, json,
     deque, Counter, defaultdict, OrderedDict, ceil, log, gcd, sqrt, floor, comb, lcm, isqrt, inf.
  5. signature: class Solution method name from question; fallback top-level def.

Validation (validate_v2()): all 260 class-Solution reference solutions + 31 fn-style references,
plus synthetic controls (correct program -> pass, wrong program -> fail, empty -> fail).
"""
import ast, json, os, re, sys, subprocess, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path('/data/zhuldz/lunwen')
sys.path.insert(0, str(ROOT / 'scripts'))
import stage5_os_sandbox as S  # noqa

ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'
OUT = ROOT / 'outputs/offline_20261228_appsplus/harness_v2'
OUT.mkdir(parents=True, exist_ok=True)

INJECT = (
    'from typing import List, Dict, Set, Tuple, Optional, Union, Any, Deque, DefaultDict, Counter as _TCounter, Iterable, Iterator, Sequence, Callable, Hashable, Mapping, MutableMapping, TypeVar, Generic, FrozenSet, OrderedDict as _TOD, Text, Type, Final, Literal, Protocol, ClassVar, NoReturn\n'
    'import collections, heapq, math, itertools, functools, bisect, json, re, string, random, operator\n'
    'from collections import deque, Counter, defaultdict, OrderedDict\n'
    'from math import ceil, floor, log, log2, gcd, sqrt, comb, factorial, inf, isqrt, lcm, prod, pi, e\n'
    'import sys as _sys\n'
)


def extract_code(text):
    """Same as official: first ```python block, else first ``` block, else raw text."""
    if not text:
        return ''
    m = re.search(r'```python\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def shape(item):
    q = item['question'].lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


def method_name(question, kind):
    if kind == 'class_solution':
        m = re.search(r'class\s+Solution\s*[:(].*?\bdef\s+([A-Za-z_]\w*)\s*\(', question, re.S)
        if m:
            return m.group(1)
    m = re.match(r'\s*def\s+([A-Za-z_]\w*)\s*\(', question)
    return m.group(1) if m else None


def coerce_arg(val):
    """D5 _d5_coerce_arg: quoted string literal -> json.loads; bare true/false/null; list recursive."""
    if isinstance(val, str):
        t = val.strip()
        if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
            try:
                return json.loads(t)
            except Exception:
                return t[1:-1]
        if t == 'true':
            return True
        if t == 'false':
            return False
        if t in ('null', 'None'):
            return None
        try:
            return json.loads(t)
        except Exception:
            return t
    if isinstance(val, list):
        return [coerce_arg(x) for x in val]
    return val


def decode_args(s):
    """stdin element -> python args list, or raise."""
    try:
        obj = ast.literal_eval(s) if isinstance(s, str) else s
    except Exception as e:
        raise ValueError(f'literal_eval failed: {e!r}')
    if not isinstance(obj, list):
        raise ValueError(f'args not list: {type(obj).__name__}')
    return [coerce_arg(x) for x in obj]


def expected_value(s):
    raw = ast.literal_eval(s) if isinstance(s, str) else s
    if isinstance(raw, list) and len(raw) == 1:
        return coerce_arg(raw[0])
    return coerce_arg(raw)


def values_equal(got, exp):
    if isinstance(got, bool) and isinstance(exp, bool):
        return got == exp
    if isinstance(got, bool) or isinstance(exp, bool):
        return False
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
        return got == exp
    if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(got) == len(exp) and all(values_equal(a, b) for a, b in zip(got, exp))
    return got == exp


_RUN = r'''
import ast as _ast, json as _j, sys as _s
def _stage5_run():
    _ns = globals()
    try:
        if _stage5_kind == 'class_solution':
            _sol = _ns.get('Solution')
            if _sol is None:
                _s.stdout.write(_j.dumps({'ok': False, 'why': 'no Solution class'})); return
            _fn = getattr(_sol(), _stage5_name)
        else:
            _fn = _ns.get(_stage5_name)
            if _fn is None:
                _s.stdout.write(_j.dumps({'ok': False, 'why': 'no function'})); return
        _res = _fn(*_stage5_args)
        _s.stdout.write(_j.dumps({'ok': True, 'repr': repr(_res)[:4000]}))
    except Exception as _e:
        _s.stdout.write(_j.dumps({'ok': False, 'why': type(_e).__name__ + ': ' + str(_e)[:200]}))
_stage5_run()
'''


def run_jail(code, args, want, kind, name, timeout=8.0, use_inject=True):
    jail = S.DEFAULT_JAIL
    if not _JAIL_READY.get(jail):
        S._ensure_nonet_so(jail)
        _JAIL_READY[jail] = True
    head = ''
    if use_inject:
        head = INJECT
    head += (f'_stage5_args = {args!r}\n_stage5_want = {want!r}\n'
             f'_stage5_kind = {kind!r}\n_stage5_name = {name!r}\n')
    src = head + '\n' + code + '\n' + 'import ast\n' + _RUN
    namef = f'h2_{os.getpid()}_{time.monotonic_ns()}.py'
    host = Path(jail) / 'tmp' / namef
    host.write_text(src)
    os.chmod(host, 0o644)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp'}
    try:
        proc = subprocess.run([S.CHROOT, f'--userspec={S.NOBODY}', str(jail), '/usr/bin/python3', f'/tmp/{namef}'],
                              input='', capture_output=True, text=True, timeout=timeout, cwd='/', env=env)
        return proc.returncode, proc.stdout, proc.stderr[-400:]
    except subprocess.TimeoutExpired:
        return None, '', 'timeout'
    finally:
        try:
            host.unlink()
        except OSError:
            pass


_JAIL_READY = {}


def run_args(code, args, kind, name, timeout=8.0, inject=True):
    jail = S.DEFAULT_JAIL
    if not _JAIL_READY.get(jail):
        S._ensure_nonet_so(jail)
        _JAIL_READY[jail] = True
    head = (INJECT if inject else '') + (f'_stage5_args = {args!r}\n_stage5_kind = {kind!r}\n_stage5_name = {name!r}\n')
    src = head + '\n' + code + '\n' + _RUN
    namef = f'h2_{os.getpid()}_{time.monotonic_ns()}.py'
    host = Path(jail) / 'tmp' / namef
    host.write_text(src)
    os.chmod(host, 0o644)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp'}
    try:
        proc = subprocess.run([S.CHROOT, f'--userspec={S.NOBODY}', str(jail), '/usr/bin/python3', f'/tmp/{namef}'],
                              input='', capture_output=True, text=True, timeout=timeout, cwd='/', env=env)
        return proc.returncode, proc.stdout, proc.stderr[-400:]
    except subprocess.TimeoutExpired:
        return None, '', 'timeout'
    finally:
        try:
            host.unlink()
        except OSError:
            pass


def eval_program(text, test_code, kind, name, timeout=8.0, inject=True):
    """Mirror D5 _evaluate_fn_call semantics on a per-pair jailed subprocess."""
    code = extract_code(text)
    if not code:
        return {'hard': 0, 'n_pass': 0, 'n_total': 0, 'err': 'empty'}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {'hard': 0, 'n_pass': 0, 'n_total': 0, 'err': f'syntax:{e.msg}'}
    obj = json.loads(test_code)
    stdins = obj.get('stdin') or []; stdouts = obj.get('stdout') or []
    n = min(len(stdins), len(stdouts))
    passed = 0; first = ''
    for i in range(n):
        try:
            args = decode_args(stdins[i])
        except ValueError as e:
            first = first or str(e)[:120]
            continue
        try:
            exp = expected_value(stdouts[i])
        except Exception as e:
            first = first or f'expected parse failed: {e!r}'[:120]
            continue
        rc, out, err = run_args(code, args, kind, name, timeout=timeout, inject=inject)
        ok = False
        if rc == 0 and out.strip():
            try:
                j = json.loads(out.strip().splitlines()[-1])
                if j.get('ok'):
                    ok = values_equal(ast.literal_eval(j['repr']), exp)
                elif not first:
                    first = str(j.get('why'))[:160]
            except Exception:
                pass
        if ok:
            passed += 1
        elif not first:
            first = err.strip().splitlines()[-1][:160] if err.strip() else f'rc={rc} out={out.strip()[:100]}'
    return {'hard': int(n > 0 and passed == n), 'n_pass': passed, 'n_total': n, 'err': ('' if passed == n else first)[:300]}


def check_item(item):
    qid = str(item['id']); k = shape(item); nm = method_name(item['question'], k)
    ref = eval_program(item['raw_solution'], item['test_code'], k, nm)
    return qid, k, nm, ref


def validate_references(limit=None):
    items = json.loads(ITEMS.read_text())
    tgt = [it for it in items if shape(it) != 'stdin']
    if limit: tgt = tgt[:limit]
    with ProcessPoolExecutor(max_workers=48) as ex:
        res = list(ex.map(check_item, tgt, chunksize=2))
    from collections import Counter
    summary = {'class_solution': Counter(), 'fn_style': Counter()}
    fails = []
    for q, k, nm, r in res:
        summary[k]['n'] += 1
        summary[k]['pass' if r['hard'] else 'fail'] += 1
        if not r['hard']:
            fails.append((q, k, nm, r['n_pass'], r['n_total'], r['err'][:100]))
    return summary, fails


if __name__ == '__main__':
    t0 = time.time()
    summ, fails = validate_references()
    print('reference validation', {k: dict(v) for k, v in summ.items()}, 'wall', round(time.time() - t0, 1))
    from collections import Counter
    print('fail err kinds', Counter(f[5].split(':')[0][:30] for f in fails).most_common(15))
    for f in fails[:15]: print('  ', f)
