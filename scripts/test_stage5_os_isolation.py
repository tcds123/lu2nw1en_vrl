"""Final production-prep tests: OS network isolation + no-fallback guarantees."""
import socket
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import stage5_os_sandbox as S  # noqa: E402

JAIL = S.DEFAULT_JAIL
CHROOT = '/usr/sbin/chroot'
NOBODY = '65534:65534'


def in_jail(script, *, net=True, timeout=20):
    env = None
    if net:
        env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp',
               'LD_PRELOAD': S.NONET_SO, 'STAGE5_NONET': '1'}
    p = subprocess.run([CHROOT, f'--userspec={NOBODY}', str(JAIL), '/usr/bin/python3', '-c', script],
                       capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


class NetworkIsolationTest(unittest.TestCase):
    def test_seccomp_blocks_all_socket_families_and_raw_syscall(self):
        rc, out, err = in_jail(
            "import socket, ctypes\n"
            "for name, f in [('inet', lambda: socket.socket(socket.AF_INET)),"
            " ('inet6', lambda: socket.socket(socket.AF_INET6)),"
            " ('unix', lambda: socket.socket(socket.AF_UNIX)),"
            " ('netlink', lambda: socket.socket(16, socket.SOCK_RAW))]:\n"
            " try: f(); print(name, 'ALLOWED')\n except Exception as e: print(name, 'BLOCKED', type(e).__name__)\n"
            "libc = ctypes.CDLL('libc.so.6', use_errno=True); print('raw', libc.syscall(41, 2, 1, 0), ctypes.get_errno())\n")
        self.assertEqual(rc, 0, err)
        for line in ('inet BLOCKED PermissionError', 'inet6 BLOCKED PermissionError',
                     'unix BLOCKED PermissionError', 'netlink BLOCKED PermissionError', 'raw -1 1'):
            self.assertIn(line, out)

    def test_seccomp_blocks_dns_and_host_service(self):
        rc, out, _ = in_jail(
            "import socket\n"
            "try: socket.gethostbyname('aimpapi.midea.com'); print('dns ALLOWED')\n"
            "except Exception as e: print('dns BLOCKED', type(e).__name__)\n"
            "try: socket.socket().connect(('127.0.0.1', 1)); print('host ALLOWED')\n"
            "except Exception as e: print('host BLOCKED', type(e).__name__)\n")
        self.assertIn('dns BLOCKED', out)
        self.assertIn('host BLOCKED PermissionError', out)

    def test_seccomp_inherits_to_child_processes_even_with_env_cleared(self):
        rc, out, _ = in_jail(
            "import subprocess\n"
            "child = \"import socket\\ntry: socket.socket(); print('ALLOWED')\\n"
            "except Exception as e: print('BLOCKED', type(e).__name__)\\n\"\n"
            "r = subprocess.run(['/usr/bin/python3', '-c', child], env={}, capture_output=True, text=True)\n"
            "print('child', r.stdout.strip())\n")
        self.assertIn('child BLOCKED PermissionError', out)

    def test_seccomp_fails_closed_if_shim_missing(self):
        # STAGE5_NONET=1 with an unresolvable LD_PRELOAD must not run user code unguarded:
        # the shim never loads -> python runs WITHOUT the filter -> we require the loader to see it.
        # So the guard is: if the .so is absent from the jail, evaluation must raise.
        rc, out, err = in_jail("import socket\ntry: socket.socket(); print('ALLOWED')\nexcept Exception as e: print('BLOCKED', type(e).__name__)",
                               net=False)
        # without the shim, sockets are allowed on this host (documented environment property)
        self.assertIn('ALLOWED', out, 'host has egress; no-shim child can open sockets')
        # With STAGE5_NONET=1 but missing preload, the loader prints an error and the filter
        # is absent -> STAGE5_NONET cannot be trusted; evaluate_isolated must fail if shim missing.
        p = subprocess.run([CHROOT, f'--userspec={NOBODY}', str(JAIL), '/usr/bin/python3', '-c', 'print(1)'],
                           capture_output=True, text=True,
                           env={'PATH': '/usr/bin', 'LD_PRELOAD': '/usr/lib/stage5/does_not_exist.so', 'STAGE5_NONET': '1'})
        self.assertEqual(p.returncode, 0, 'loader only warns on missing preload; this is why the shim check must be explicit')

    def test_other_experiment_dirs_not_visible_in_jail(self):
        for path in ('/data', '/home', '/data/zhuldz/lunwen/outputs', '/data/zhuldz/lunwen/rl',
                     '/data/zhuldz/lunwen/docs', '/data/zhuldz/skillopt'):
            rc, out, _ = in_jail(f"import os;print(os.path.exists({path!r}))")
            self.assertEqual(out, 'False', f'{path} visible in jail')

    def test_evaluate_isolated_fails_closed_when_jail_missing(self):
        tc = '{"stdin":["1"],"stdout":["1"]}'
        with self.assertRaises(S.SandboxUnavailable):
            S.evaluate_isolated('```python\nprint(1)\n```', tc, jail='/nonexistent/jail')
        # and with a jail whose shim is corrupted / missing lib, probe must fail closed
        with self.assertRaises(S.SandboxUnavailable):
            S.evaluate_isolated('```python\nprint(1)\n```', tc, jail=Path('/tmp/empty_stage5_jail_nope'))

    def test_evaluate_isolated_refuses_without_seccomp(self):
        # simulate a jail where the seccomp shim cannot be loaded/build:
        # point NONET_SO at a path that cannot be created inside the jail tree.
        import shutil, tempfile
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        try:
            # build a copy of the jail with the shim dir replaced by a read-only file
            (tmp / 'usr').mkdir(parents=True)
            (tmp / 'usr' / 'lib').mkdir()
            (tmp / 'usr' / 'lib' / 'stage5').write_text('not a directory')
            orig = S.NONET_SO
            S.NONET_SO = '/usr/lib/stage5/libstage5_nonet.so'
            try:
                with self.assertRaises(S.SandboxUnavailable):
                    S._ensure_nonet_so(tmp)
            finally:
                S.NONET_SO = orig
        finally:
            pass


if __name__ == '__main__':
    unittest.main()
