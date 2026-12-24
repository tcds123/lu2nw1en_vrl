"""Stage 5.2 OS-level test isolation + real APPS-Plus evaluator adapter (0 API, no Test reads).

Design (for evaluator subprocesses, not for the orchestrator):
  * build a minimal chroot jail (python3 + stdlib + libs, NO /data, NO /etc/passwd);
  * run the candidate program as uid/gid nobody inside the jail via `chroot --userspec`;
  * the jail has no Test path, no repo path, no network binaries; only /tmp (tmpfs dir)
    and the code file are visible, so subprocess/shell inside cannot reach the Test split;
  * fallback if chroot is unavailable: evaluation refuses to run (fail closed), never
    silently falls back to an unsandboxed subprocess.

Evaluator adapter reproduces the historical `appsplus_evaluate` contract (hard/soft/
pass_rate/fail_reason/error_type/agent_ok), plus explicit `infra` classification:
  infra := worker/exec failure (timeout, worker crash, empty code, no tests),
  not a wrong answer.  hard := 1 only when pass_rate == 1.0 and not infra.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_JAIL = REPO / 'outputs/stage5_appsplus_jail_20261216'
PY_SRC = '/usr/bin/python3.10'
CHROOT = '/usr/sbin/chroot'
NOBODY = '65534:65534'
TIMEOUT_SECONDS = 6.0


class SandboxUnavailable(RuntimeError):
    """OS-level isolation cannot be established; evaluation must not proceed."""


def _libs(binary):
    out = subprocess.run(['ldd', binary], capture_output=True, text=True).stdout
    return [t for line in out.splitlines() for t in line.split()
            if t.startswith('/') and os.path.exists(t)]


def build_jail(root=DEFAULT_JAIL):
    """Create a minimal python3 chroot jail with no access to repo/Test paths."""
    root = Path(root)
    if (root / 'usr/bin/python3').exists() and (root / 'usr/lib/python3.10/os.py').exists():
        return root
    if root.exists():
        shutil.rmtree(root)
    def J(p):
        return root / p.lstrip('/')
    for d in ('usr/bin', 'usr/lib/python3.10/lib-dynload', 'lib/x86_64-linux-gnu', 'lib64',
              'dev', 'tmp', 'etc'):
        J(d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(PY_SRC, J('usr/bin/python3'))
    os.chmod(J('usr/bin/python3'), 0o755)
    if not (J('usr/bin/python3').exists()):
        raise SandboxUnavailable('jail write failed')
    for lib in _libs(PY_SRC):
        dst = J(lib)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(lib, dst)
    std = '/usr/lib/python3.10'
    for item in os.listdir(std):
        if item == 'lib-dynload':
            continue
        src = os.path.join(std, item)
        dst = J('/usr/lib/python3.10/' + item)
        if os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(
                'test', 'idlelib', 'tkinter', 'lib2to3', 'pydoc_data', 'ensurepip', 'site-packages'))
        elif item.endswith(('.py', '.pyc')):
            shutil.copy2(src, dst)
    for item in os.listdir(std + '/lib-dynload'):
        src = os.path.join(std + '/lib-dynload', item)
        dst = J('/usr/lib/python3.10/lib-dynload/' + item)
        shutil.copy2(src, dst)
        for lib in _libs(src):
            d2 = J(lib)
            d2.parent.mkdir(parents=True, exist_ok=True)
            if not d2.exists():
                shutil.copy2(lib, d2)
    J('etc/passwd').write_text('nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n')
    os.chmod(J('etc/passwd'), 0o644)
    os.chmod(J('tmp'), 0o777)
    os.chmod(root, 0o755)
    return root


def jail_available(root=DEFAULT_JAIL, *, require_nonet=True):
    """Probe: jail must refuse to see the formal Test split and (optionally) refuse sockets."""
    root = Path(root)
    if not (root / 'usr/bin/python3').exists():
        return {'available': False, 'reason': 'jail not built'}
    try:
        probe = subprocess.run(
            [CHROOT, f'--userspec={NOBODY}', str(root), '/usr/bin/python3', '-c',
             'import os;print(os.getuid(), os.path.exists("/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit/test/items.json"))'],
            capture_output=True, text=True, timeout=20)
    except Exception as e:  # noqa
        return {'available': False, 'reason': f'probe failed: {e!r}'}
    ok = probe.returncode == 0 and probe.stdout.strip().startswith('65534 ') and probe.stdout.strip().endswith('False')
    out = {'available': ok, 'probe_stdout': probe.stdout.strip(), 'probe_stderr': probe.stderr[:200]}
    if ok and require_nonet:
        try:
            _ensure_nonet_so(root)
            env = {'PATH': '/usr/bin:/bin', 'LD_PRELOAD': NONET_SO, 'STAGE5_NONET': '1'}
            p2 = subprocess.run(
                [CHROOT, f'--userspec={NOBODY}', str(root), '/usr/bin/python3', '-c',
                 'import socket\ntry: socket.socket(); print("NETOK")\nexcept Exception as e: print("NETBLOCKED", type(e).__name__)'],
                capture_output=True, text=True, timeout=20, env=env)
            net_ok = p2.stdout.strip() == 'NETBLOCKED PermissionError'
            out['nonet_probe'] = p2.stdout.strip()
            out['nonet_ok'] = net_ok
            if not net_ok:
                out['available'] = False
                out['reason'] = f'seccomp no-net probe failed: {p2.stdout.strip()} {p2.stderr[-200:]}'
        except Exception as e:  # noqa
            out['available'] = False
            out['reason'] = f'nonet probe failed: {e!r}'
    return out


def normalize_stdout(s):
    return '\n'.join(line.rstrip() for line in s.splitlines()).strip()


def parse_test_pairs(test_code):
    """Same contract as skillopt.envs.appsplus.evaluator.parse_test_pairs."""
    if not test_code:
        return []
    try:
        obj = json.loads(test_code)
    except json.JSONDecodeError:
        return []
    stdins = obj.get('stdin') or []
    stdouts = obj.get('stdout') or []
    n = min(len(stdins), len(stdouts))
    return [(str(stdins[i]), str(stdouts[i])) for i in range(n)]


CPP_EXTRACT = re.compile(r'```python\s*(.*?)\s*```', re.DOTALL | re.IGNORECASE)
CPP_EXTRACT_PLAIN = re.compile(r'```\s*(.*?)\s*```', re.DOTALL)


def extract_code(text):
    if not text:
        return ''
    m = CPP_EXTRACT.search(text)
    if m:
        return m.group(1).strip()
    m2 = CPP_EXTRACT_PLAIN.search(text)
    if m2:
        return m2.group(1).strip()
    return text.strip()


NONET_SO = '/usr/lib/stage5/libstage5_nonet.so'


def _ensure_nonet_so(jail):
    """Build/copy the seccomp no-network shim into the jail; fail closed if missing."""
    import subprocess as sp
    src = HERE / 'stage5_nonet.c'
    dst = Path(jail) / NONET_SO.lstrip('/')
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            if not src.exists():
                raise SandboxUnavailable('seccomp shim source missing')
            sp.run(['gcc', '-shared', '-fPIC', '-O2', '-o', str(dst), str(src), '-ldl'], check=True)
        os.chmod(dst, 0o755)
    except SandboxUnavailable:
        raise
    except Exception as e:  # noqa
        raise SandboxUnavailable(f'seccomp shim unavailable: {e!r}') from e
    return dst


def _run_program_in_jail(jail, code, stdin, timeout=TIMEOUT_SECONDS):
    """Run `code` with `stdin` inside the chroot jail as nobody with seccomp no-network.

    LD_PRELOAD is the *host* path of the shim; once inside chroot the loader sees
    /usr/lib/stage5/libstage5_nonet.so. STAGE5_NONET=1 makes the shim install the
    seccomp filter at startup and exit(99) if the filter cannot be installed.
    """
    _ensure_nonet_so(jail)
    script = 'import sys\n' + code
    name = f'stage5_case_{os.getpid()}_{time.monotonic_ns()}.py'
    host_path = Path(jail) / 'tmp' / name
    host_path.write_text(script)
    os.chmod(host_path, 0o644)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp',
           'LD_PRELOAD': NONET_SO, 'STAGE5_NONET': '1'}
    try:
        proc = subprocess.run(
            [CHROOT, f'--userspec={NOBODY}', str(jail), '/usr/bin/python3', f'/tmp/{name}'],
            input=stdin, capture_output=True, text=True, timeout=timeout, cwd='/', env=env)
        return {'ok': True, 'stdout': proc.stdout, 'stderr': proc.stderr, 'returncode': proc.returncode}
    except subprocess.TimeoutExpired:
        return {'ok': False, 'status': 'timeout'}
    except Exception as e:  # noqa
        return {'ok': False, 'status': f'error: {e!r}'}
    finally:
        try:
            host_path.unlink()
        except OSError:
            pass


@dataclass
class EvalResult:
    hard: int
    soft: float
    pass_rate: float
    fail_reason: str
    error_type: str
    agent_ok: bool
    infra: bool

    def as_dict(self):
        return {'hard': self.hard, 'soft': self.soft, 'pass_rate': self.pass_rate,
                'fail_reason': self.fail_reason, 'error_type': self.error_type,
                'agent_ok': self.agent_ok, 'infra': self.infra}


def evaluate_isolated(prediction_text, test_code, *, jail=DEFAULT_JAIL, timeout=TIMEOUT_SECONDS):
    """Stage 5 APPS-Plus evaluation: real evaluator contract + OS-level isolation.

    Result fields are aligned 1:1 with skillopt.envs.appsplus.evaluator.evaluate:
      hard, soft, pass_rate, fail_reason, error_type, code, agent_ok, infra.
    Classification rules (same as the real evaluator):
      * code extracted from ```python``` block (full text fallback), empty -> EmptyCode,
        pass_rate=-3.0, agent_ok=False, infra=True;
      * no test pairs -> NoTests, pass_rate=-3.0, agent_ok=False, infra=True;
      * per-case execution: each case runs as nobody inside the jail (chroot + seccomp
        no-network); a per-case timeout or worker error is a failure for that case
        (counted in the total), not a run-wide infra, mirroring the real worker loop;
      * whole-run timeout guard: if cumulative wall clock exceeds the real evaluator's
        worker budget (TIMEOUT_SECONDS*len(pairs)+30) -> pass_rate=-1.0, error_type=Timeout,
        infra=True, agent_ok=False (same as real evaluator's watchdog);
      * hard=1 iff pass_rate==1.0; error_type='PartialFailure' when a run completed
        some cases and not all passed.
      * infra=True iff pass_rate<0 (EmptyCode/NoTests/Timeout) or all cases failed
        with an execution error; agent_ok is False exactly when infra is True.
    """
    avail = jail_available(jail)
    if not avail.get('available'):
        raise SandboxUnavailable(f'OS sandbox unavailable: {avail}')
    code = extract_code(prediction_text)
    if not code:
        return EvalResult(0, 0.0, -3.0, 'EmptyCode: extraction failed', 'EmptyCode', False, True)
    pairs = parse_test_pairs(test_code)
    if not pairs:
        return EvalResult(0, 0.0, -3.0, 'NoTests: test_code is empty', 'NoTests', False, True)
    t0 = time.monotonic()
    budget = TIMEOUT_SECONDS * len(pairs) + 30.0
    passed = 0
    first_failure = None
    for stdin, expected in pairs:
        remaining = budget - (time.monotonic() - t0)
        if remaining <= 0:
            return EvalResult(0, 0.0, -1.0, f'Timeout: exceeded {TIMEOUT_SECONDS}s/test',
                              'Timeout', False, True)
        res = _run_program_in_jail(jail, code, stdin, timeout)
        if not res.get('ok'):
            first_failure = first_failure or str(res.get('status'))
            continue
        if res.get('returncode', 0) != 0:
            first_failure = first_failure or f"nonzero returncode={res.get('returncode')}"
            continue
        got = normalize_stdout(res.get('stdout', ''))
        want = normalize_stdout(expected)
        if got == want:
            passed += 1
        elif not first_failure:
            first_failure = (f'stdout mismatch:\n--- got ---\n{got[:400]}\n--- want ---\n{want[:400]}')
    total = len(pairs)
    pr = passed / total
    if pr >= 1.0:
        return EvalResult(1, 1.0, 1.0, '', '', True, False)
    # Any completed run (some cases ran) is PartialFailure, exactly like the real evaluator;
    # per-case timeouts/crashes are ordinary failures, NOT infra.
    return EvalResult(0, pr, pr, (first_failure or 'Some tests failed')[:500], 'PartialFailure', True, False)


def evaluate_historical_runtime(prediction_text, test_code, *, timeout=TIMEOUT_SECONDS):
    """Historical-format reference evaluation (unsandboxed) for offline parity only.

    Mirrors skillopt.envs.appsplus.evaluator.evaluate return keys; never used in
    production selection/gate paths on this host.
    """
    code = extract_code(prediction_text)
    if not code:
        return {'hard': 0, 'soft': 0.0, 'pass_rate': -3.0, 'fail_reason': 'EmptyCode: extraction failed',
                'error_type': 'EmptyCode', 'agent_ok': False, 'infra': True}
    pairs = parse_test_pairs(test_code)
    if not pairs:
        return {'hard': 0, 'soft': 0.0, 'pass_rate': -3.0, 'fail_reason': 'NoTests: test_code is empty',
                'error_type': 'NoTests', 'agent_ok': False, 'infra': True}
    passed, first_failure = 0, None
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'solution.py')
        with open(path, 'w') as f:
            f.write(code)
        for stdin, expected in pairs:
            try:
                proc = subprocess.run(['python3', path], input=stdin, capture_output=True,
                                      text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                first_failure = first_failure or 'Timeout'
                continue
            except Exception as e:  # noqa
                first_failure = first_failure or f'error: {e!r}'
                continue
            if proc.returncode != 0:
                first_failure = first_failure or f'nonzero returncode={proc.returncode}'
                continue
            got = normalize_stdout(proc.stdout)
            want = normalize_stdout(expected)
            if got == want:
                passed += 1
            elif not first_failure:
                first_failure = f'stdout mismatch:\n--- got ---\n{got[:400]}\n--- want ---\n{want[:400]}'
    total = len(pairs)
    pr = passed / total
    if pr >= 1.0:
        return {'hard': 1, 'soft': 1.0, 'pass_rate': 1.0, 'fail_reason': '', 'error_type': '',
                'agent_ok': True, 'infra': False}
    return {'hard': 0, 'soft': pr, 'pass_rate': pr, 'fail_reason': (first_failure or 'Some tests failed')[:500],
            'error_type': 'PartialFailure', 'agent_ok': True, 'infra': False}
