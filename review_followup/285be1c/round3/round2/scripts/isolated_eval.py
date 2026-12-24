"""Stage 5 OS-sandbox evaluation adapters used for every execution of historical
generated programs in this round.

Every candidate program (stdin mode) runs as uid nobody inside the existing
chroot jail outputs/stage5_appsplus_jail_20261216 (no /data, no repo, no shell,
seccomp no-network shim), one fresh interpreter per (case, call attempt).

fn-call mode: the solution module and the driver are written into a fresh
private directory inside <jail>/tmp (mode 0700 owned by nobody... actually the
parent creates a dir with 0777 inside jail/tmp so nobody can read it, and the
driver runs from jail), executed with `chroot --userspec=65534:65534`, with the
same seccomp no-network shim, rlimit AS/FSIZE/NPROC set by the driver's wrapper
or by the parents of the interpreter via a tiny launcher. We use `python3 -c`
launchers through the jail for stdin, and a launcher script doing
resource.setrlimit before running the driver for fn-call.
"""
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CHROOT = "/usr/sbin/chroot"
NOBODY = "65534:65534"
JAIL = Path("/data/zhuldz/lunwen/outputs/stage5_appsplus_jail_20261216")
NONET_SO = "/usr/lib/stage5/libstage5_nonet.so"
TIMEOUT = 6.0
MEM_LIMIT_BYTES = 1024 * 1024 * 1024  # 1 GiB address space per case
FSIZE_LIMIT = 32 * 1024 * 1024


def _env():
    return {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
            "LD_PRELOAD": NONET_SO, "STAGE5_NONET": "1"}


def _avail():
    p = subprocess.run([CHROOT, f"--userspec={NOBODY}", str(JAIL), "/usr/bin/python3", "-c",
                        "import os;print(os.getuid())"], capture_output=True, text=True, timeout=20,
                       env=_env())
    return p.returncode == 0 and p.stdout.strip() == "65534"


AVAILABLE = _avail()


def _jail_tmp():
    return JAIL / "tmp"


def _write_tmp(prefix, content, mode=0o644):
    name = f"{prefix}_{os.getpid()}_{uuid.uuid4().hex[:10]}.py"
    host = _jail_tmp() / name
    host.write_text(content, encoding="utf-8")
    os.chmod(host, mode)
    return name, host


def run_stdin_case(code, stdin_text, timeout=TIMEOUT, stream_json=False):
    """Run `code` as stdin program inside jail. Returns dict(ok, status, stdout, returncode)."""
    if not AVAILABLE:
        return {"ok": False, "status": "sandbox_unavailable"}
    if stream_json:
        # mimic upstream APPS-Plus data storage: fn-call items store the args list as JSON
        # (stdin element text is "[4, 5]" or "[[1, 5, 2]]"), not escaped Python str()
        stdin_text = json.dumps(stdin_text)
    script = ("import sys as _s, resource as _r\n"
              f"_r.setrlimit(_r.RLIMIT_AS, ({MEM_LIMIT_BYTES}, {MEM_LIMIT_BYTES}))\n"
              f"_r.setrlimit(_r.RLIMIT_FSIZE, ({FSIZE_LIMIT}, {FSIZE_LIMIT}))\n"
              "try:\n"
              "    _r.setrlimit(_r.RLIMIT_NPROC, (64, 64))\n"
              "except Exception:\n"
              "    pass\n"
              + code)
    try:
        proc = subprocess.run([CHROOT, f"--userspec={NOBODY}", str(JAIL), "/usr/bin/python3", "-c", script],
                              input=stdin_text, capture_output=True, text=True, timeout=timeout,
                              cwd="/", env=_env())
        return {"ok": True, "stdout": proc.stdout, "stderr": proc.stderr[-800:], "returncode": proc.returncode}
    except subprocess.TimeoutExpired:
        return {"ok": False, "status": "timeout"}
    except Exception as e:  # noqa
        return {"ok": False, "status": f"error: {e!r}"}


def run_fncall_case(files: dict[str, str], driver_name: str, driver_src: str, timeout=TIMEOUT):
    """Run a fn-call driver + solution modules inside the jail as a single `-c` script.

    The driver does `from <solution_name> import *`; we materialise each module
    with types.ModuleType + exec (no files inside the jail are needed).
    Returns dict(ok, status, stdout, returncode, stderr).
    """
    if not AVAILABLE:
        return {"ok": False, "status": "sandbox_unavailable"}
    # module files = all .py files in `files` except the driver
    mods = {k[:-3]: v for k, v in files.items() if k.endswith(".py") and k != driver_name}
    pre = ["import sys as _S, types as _T, resource as _R",
           f"_R.setrlimit(_R.RLIMIT_AS, ({MEM_LIMIT_BYTES}, {MEM_LIMIT_BYTES}))",
           f"_R.setrlimit(_R.RLIMIT_FSIZE, ({FSIZE_LIMIT}, {FSIZE_LIMIT}))",
           "try:\n    _R.setrlimit(_R.RLIMIT_NPROC, (64, 64))\nexcept Exception:\n    pass"]
    for name, src in mods.items():
        pre.append(f"_m = _T.ModuleType({name!r}); _m.__dict__['__file__'] = {name + '.py'!r}; "
                   f"import builtins as _B; _m.__dict__['__builtins__'] = _B; "
                   f"exec(compile({src!r}, {name + '.py'!r}, 'exec'), _m.__dict__); _S.modules[{name!r}] = _m")
    # driver: `from X import *` works through sys.modules; run in __main__-like namespace
    pre.append("__name__ = '__main__'")
    pre.append(f"exec(compile({driver_src!r}, {driver_name!r}, 'exec'), globals())")
    script = "\n".join(pre)
    try:
        proc = subprocess.run([CHROOT, f"--userspec={NOBODY}", str(JAIL), "/usr/bin/python3", "-c", script],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                              cwd="/", env=_env())
        return {"ok": True, "stdout": proc.stdout, "stderr": proc.stderr[-800:], "returncode": proc.returncode}
    except subprocess.TimeoutExpired:
        return {"ok": False, "status": "timeout"}
    except Exception as e:  # noqa
        return {"ok": False, "status": f"error: {e!r}"}
