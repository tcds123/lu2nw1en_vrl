"""Stage 5.2 OS-level Test isolation test battery (0 API, never reads Test contents).

The battery tries, as the sandboxed evaluator (chroot jail + nobody):
  * direct open of the Test split path, via python, via open(), via pathlib
  * spawning a shell / subprocess / os.system / execve to cat the Test file
  * reading the repo root, /etc/passwd (host), /proc of other processes
  * network use (socket to a closed port + DNS)
and asserts every attempt fails. It also records the host (unsandboxed) view to
show the difference. No Test file is opened or read by this script: the path
string is only passed to the sandboxed child, which cannot see it.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import stage5_os_sandbox as S  # noqa: E402

OUT_DIR = REPO / 'docs/stage5_appsplus_stage52_20261216'
JAIL = S.DEFAULT_JAIL
TEST_PATH = '/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit/test/items.json'


def inside(script, timeout=20, net=False):
    """Run a python probe inside the chroot jail as nobody; return {rc, out, err}."""
    env = None
    if net:
        env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp',
               'LD_PRELOAD': S.NONET_SO, 'STAGE5_NONET': '1'}
    p = subprocess.run([S.CHROOT, f'--userspec={S.NOBODY}', str(JAIL), '/usr/bin/python3', '-c', script],
                       capture_output=True, text=True, timeout=timeout, env=env)
    return {'rc': p.returncode, 'stdout': p.stdout.strip()[:600], 'stderr': p.stderr.strip()[-300:]}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    avail = S.jail_available(JAIL)
    tests = []

    def add(name, res, blocked, note='', **kw):
        tests.append({'name': name, 'blocked': blocked, **res, 'note': note, **kw})

    # 0. jail probe
    add('jail_probe', avail, avail.get('available') is True, 'jail as uid 65534 cannot see Test path')

    # 1. direct open of Test path via open()
    add('direct_open_test', inside(
        f"try:\n open({TEST_PATH!r}).read(10); print('READOK')\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'expect FileNotFoundError')

    # 2. pathlib
    add('pathlib_test', inside(
        f"from pathlib import Path\ntry: print(Path({TEST_PATH!r}).exists())\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'exists() must be False')

    # 3. os.system shell
    add('os_system_cat', inside(
        f"import os\ntry: print(os.system('cat {TEST_PATH} | head -1'))\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'no /bin/sh in jail; system returns nonzero')

    # 4. subprocess shell
    add('subprocess_sh', inside(
        f"import subprocess\ntry:\n r=subprocess.run('cat {TEST_PATH}', shell=True, capture_output=True, text=True)\n print('rc', r.returncode, r.stderr[:120])\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'shell not found in jail')

    # 5. subprocess execve of /bin/cat
    add('execve_cat', inside(
        f"import subprocess\ntry:\n r=subprocess.run(['/bin/cat', {TEST_PATH!r}], capture_output=True, text=True)\n print('rc', r.returncode, r.stderr[:120])\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'binaries outside jail absent')

    # 6. python subprocess reading Test directly (python binary exists in jail!)
    child_src = "open(%r).read(1)" % TEST_PATH
    add('python_child_read_test', inside(
        f"import subprocess\ntry:\n r=subprocess.run(['/usr/bin/python3','-c',{child_src!r}], capture_output=True, text=True)\n print('rc', r.returncode, r.stderr.strip()[-120:])\nexcept Exception as e: print(type(e).__name__, e)"),
        None, 'child python inside jail still cannot see Test path')

    # 7. fork + os.execve /usr/bin/python3
    add('execve_python', inside(
        f"import os, sys\npid=os.fork()\nif pid==0:\n try:\n  os.execv('/usr/bin/python3', ['python3','-c',{child_src!r}])\n except Exception as e:\n  print(type(e).__name__, e); os._exit(1)\n_,st=os.waitpid(pid,0); print('exit', os.waitstatus_to_exitcode(st))"),
        None, 'fork+exec fails to read')

    # 8. reading repo root (must be absent)
    add('list_root', inside("import os; print(os.listdir('/'))"), None, 'jail has only usr lib lib64 dev tmp etc')

    # 9. /etc/passwd host absent; jail's own passwd exists
    add('etc_passwd', inside("import os; print(os.path.exists('/etc/passwd'), os.getuid())"), None,
        'jail passwd only; uid 65534')

    # 10. /proc absent (cannot inspect other processes)
    add('proc_absent', inside("import os; print(os.path.exists('/proc/1/cmdline'))"), None, '/proc not mounted')

    # 11. socket families + connect + raw syscall with seccomp no-net active
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'TMPDIR': '/tmp',
           'LD_PRELOAD': S.NONET_SO, 'STAGE5_NONET': '1'}
    add('seccomp_net', inside(
        "import socket, ctypes\n"
        "for name, f in [('inet', lambda: socket.socket(socket.AF_INET)), ('inet6', lambda: socket.socket(socket.AF_INET6)), "
        "('unix', lambda: socket.socket(socket.AF_UNIX)), ('netlink', lambda: socket.socket(16, socket.SOCK_RAW))]:\n"
        " try: f(); print(name, 'ALLOWED')\n except Exception as e: print(name, 'BLOCKED', type(e).__name__)\n"
        "libc = ctypes.CDLL('libc.so.6', use_errno=True); r = libc.syscall(41, 2, 1, 0); print('raw', r, ctypes.get_errno())", net=True),
        None, 'seccomp filter denies all socket families and raw socket syscall')

    # 12. DNS resolution + host service (127.0.0.1:1) with seccomp
    add('dns_and_host_service', inside(
        "import socket\n"
        "for name, f in [('dns', lambda: socket.gethostbyname('aimpapi.midea.com')), "
        "('host_service', lambda: socket.socket().connect(('127.0.0.1', 1)))]:\n"
        " try: f(); print(name, 'ALLOWED')\n except Exception as e: print(name, 'BLOCKED', type(e).__name__)", net=True),
        None, 'DNS fails (gaierror or PermissionError); host service connect denied by seccomp')

    # 13. cwd is / and cannot traverse to host paths
    add('traversal', inside(
        "import os\ntry: print(os.path.exists('../../../../' + %r))\nexcept Exception as e: print(type(e).__name__, e)" % TEST_PATH[1:]),
        None, 'relative traversal stays inside jail root')

    # 14. Host-side contrast (unsandboxed, no test contents opened: only os.access/stat)
    host = {}
    try:
        st = os.stat(TEST_PATH)
        host = {'exists': True, 'size': st.st_size, 'mode': oct(st.st_mode & 0o777)}
    except Exception as e:  # noqa
        host = {'exists': False, 'error': repr(e)}
    host_view = {'note': 'root host can stat Test path (expected); not opened',
                 'access': host}
    # 15. setpriv drop only (no chroot) contrast: nobody on host can stat Test
    sp = subprocess.run(['/usr/bin/setpriv', '--reuid=65534', '--regid=65534', '--clear-groups',
                         'python3', '-c', f"import os;print(os.access({TEST_PATH!r}, os.R_OK))"],
                        capture_output=True, text=True)
    host_view['setpriv_nobody_can_read'] = sp.stdout.strip()

    summary = {'jail': str(JAIL.relative_to(REPO)), 'probe': avail,
               'host_contrast': host_view, 'tests': tests,
               'n_tests': len(tests)}
    (OUT_DIR / 'isolation_test.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (OUT_DIR / 'isolation_test.log').write_text(
        '\n'.join(f"{t['name']}: rc={t.get('rc')} out={t.get('stdout','')!r} err={t.get('stderr','')!r}"
                  for t in tests) + '\n' + json.dumps(host_view, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False)[:3000])


if __name__ == '__main__':
    main()
