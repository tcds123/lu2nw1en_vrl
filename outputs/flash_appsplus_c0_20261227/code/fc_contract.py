#!/usr/bin/env python3
"""Flash APPS-Plus C0 experiment — frozen contract (model, gateway, prompts, judge).

This module is imported by every Flash stage (S0 eval, A0fix rounds, AR, formal eval).
All identities are pinned by hash in manifest.json; nothing here reads or writes
the GLM weekend directory.
"""
from __future__ import annotations

import os as _os
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
EXP = Path(_os.environ.get('FC_EXP', str(ROOT / 'outputs/flash_appsplus_c0_20261227')))
CODE = Path(__file__).resolve().parent
HERE = EXP

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, '/data/zhuldz/skillopt')

# ---------------------------------------------------------------- model / gateway
# Dedicated Flash gateway (configs/models_aimp_flash_newgw.local.yaml) — the same endpoint
# used by the accepted nonempty-Flash protocol on 2026-12-23 and by the 2026-12-15 probe.
FLASH_ROUTE = 'https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1'
FLASH_WIRE_MODEL = 'deepseek_v4'
FLASH_LABEL = 'deepseek-v4-flash'
FLASH_CREDS = ROOT / 'configs/models_aimp_flash_newgw.local.yaml'
THINKING = 'off'                      # reasoning_effort='none', SSE must have no reasoning channel
SOLVER_T = 0.0
SOLVER_MAX_TOKENS = 16384
EDIT_T = 0.3                          # distill / merge / compose (A0fix ROLE_CAPS)
EDIT_CAPS = {'distill': 2500, 'merge': 8192, 'compose': 4096}
REWRITE_T = (0.7, 0.8, 0.9, 0.7)      # A0fix TEMP per slot (editor temperature, NOT solver)
REWRITE_CAP = 4096
AR_DIAG_T, AR_DIAG_CAP = 0.3, 16384   # weekend AR: temperature 0.3, max_tokens 16384
AR_REVISE_T, AR_REVISE_CAP = 0.3, 16384
RPM = float(_os.environ.get('FC_RPM', '24'))   # dynamic rate ceiling (requests/min); adapted downward on errors
WORKERS_DEFAULT = int(_os.environ.get('FC_WORKERS', '8'))
TIMEOUT_S = 600.0

# ---------------------------------------------------------------- data identities
DATA = ROOT / 'data/appsplus_seed42_boltonsplit'
TRAIN_ITEMS = DATA / 'train/items.json'
VAL_ITEMS = DATA / 'val/items.json'
TEST_ITEMS = DATA / 'test/items.json'
MB = ROOT / 'outputs/stage5_mini_benchmark'
MINI_DEV = MB / 'mini_dev.json'
MINI_VERIFY = MB / 'mini_verify.json'
MANIFEST_STAGE5 = ROOT / 'docs/stage5_appsplus_manifest_20261216.json'

S_SKILL = ROOT / 'outputs/stage5_formal_20261219/FINAL_FREEZE/S0.md'
K_SKILL = ROOT / 'rl/train/verl1/outputs/crossmodel_baseline/appsplus-skillopt-flash-20261111-v2/train/best_skill.md'
S_SHA = '40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2'
K_SHA = 'a4f8518ca49e6d0df6d6db6320924d448ff416515d3dca41e06a82aa8ef79bea'

KNOWN_13 = ['1123', '1213', '2063', '2473', '3131', '3424', '4730', '529', '5611', '562', '6341', '6539', '6939']


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- shared solver contract
# ONE outer prompt for every arm (S, K, A0fix, P, R) and every stage (train / gate / mini / test).
# It states the task contract visible before reasoning: problems arrive either as stdin/stdout
# or with a class-Solution / function signature, and the answer is matched by value (fn-call)
# or by stdout. Only the skill text differs between arms.
SOLVER_SYSTEM_TEMPLATE = (
    "You are an expert Python programmer solving competitive-programming problems.\n\n"
    "{skill_section}## Task Format\n"
    "Each problem statement is shown exactly as written. It may use one of two interfaces:\n"
    "- stdin/stdout: the statement specifies input and output; your program reads from standard input "
    "and writes the answer to standard output.\n"
    "- class Solution / function signature: the statement begins with `class Solution` (a method) or a "
    "top-level function `def name(...)`; you must implement exactly that class/method or function "
    "(same name and parameters) and return the required value; do not read stdin or print.\n"
    "Solve the problem for arbitrary valid inputs under the constraints.\n"
)

SOLVER_USER_TEMPLATE = (
    "## Problem\n{question}\n\n"
    "## Instruction\n"
    "Write a complete, self-contained Python program. If the problem gives a `class Solution` or a "
    "top-level function signature, implement exactly that interface and return the answer; otherwise read "
    "from stdin and write to stdout. Do NOT read from any file. Output the solution inside a single "
    "```python ... ``` code block."
)


def skill_section(skill_text: str) -> str:
    return f"## Skill\n{skill_text.strip()}\n\n" if skill_text and skill_text.strip() else ''


def solver_system(skill_text: str) -> str:
    return SOLVER_SYSTEM_TEMPLATE.format(skill_section=skill_section(skill_text))


def solver_user(item: dict) -> str:
    return SOLVER_USER_TEMPLATE.format(question=item['question'])


# ---------------------------------------------------------------- C0 judge (frozen)
# 2474 stdin items: official stage5 stdin evaluator (OS jail).
# 291 non-stdin items: fixed harness_v2 (D5 fn-call semantics, chroot per pair).
def item_shape(item: dict) -> str:
    import harness_v2 as H2
    return H2.shape(item)


JAIL = ROOT / 'outputs/stage5_appsplus_jail_20261216'


def judge_c0(item: dict, content: str) -> dict:
    """C0 verdict for one (item, model response text). Returns hard/soft/pass_rate/reason/infra/agent_ok."""
    import harness_v2 as H2
    import stage5_os_sandbox as S
    if str(S.DEFAULT_JAIL) != str(JAIL):
        S.DEFAULT_JAIL = JAIL
    if str(H2.S.DEFAULT_JAIL) != str(JAIL):
        H2.S.DEFAULT_JAIL = JAIL
    k = H2.shape(item)
    if k == 'stdin':
        r = S.evaluate_isolated(content, item['test_code'], jail=JAIL)
        return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'pass_rate': r.pass_rate,
                'reason': (r.fail_reason or r.error_type or '')[:500], 'error_type': r.error_type,
                'infra': bool(r.infra), 'agent_ok': bool(r.agent_ok), 'route': 'stdin'}
    nm = H2.method_name(item['question'], k)
    e = H2.eval_program(content or '', item['test_code'], k, nm)
    hard = int(e['hard'])
    n = max(1, int(e['n_total'] or 1))
    pr = e['n_pass'] / n if e['n_total'] else 0.0
    return {'hard': hard, 'soft': round(pr, 4), 'pass_rate': round(pr, 4), 'reason': ('' if hard else str(e['err'])[:500]),
            'error_type': '' if hard else 'PartialFailure', 'infra': False, 'agent_ok': True, 'route': 'fn_call',
            'n_pass': e['n_pass'], 'n_total': e['n_total']}


# ---------------------------------------------------------------- quota ledger (outbound requests + tokens)
class Quota:
    """Process-shared hard quota on OUTBOUND HTTP requests and total tokens.

    Persisted to state/quota.json after each reservation/settlement (atomic replace).
    Hard limits: requests <= 18000, (input+output) tokens <= 150_000_000; warn at 120M.
    Unknown usage is charged conservatively (prompt bytes + max_tokens).
    """

    def __init__(self, path=None, max_requests=18000, max_tokens=150_000_000, warn_tokens=120_000_000):
        import threading
        self.path = Path(path) if path else EXP / 'state/quota.json'
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.warn_tokens = warn_tokens
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            d = json.loads(self.path.read_text())
        else:
            d = {'requests': 0, 'tokens': 0, 'reserved_tokens_inflight': 0, 'reserved_requests_inflight': 0,
                 'by_role': {}, 'started_utc': None, 't0_iso': None}
        self.d = d

    def _save(self):
        tmp = self.path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(self.d, indent=1))
        import os
        os.replace(tmp, self.path)

    def begin(self, role, est_reserved_tokens):
        with self.lock:
            if self.d['requests'] + self.d['reserved_requests_inflight'] + 1 > self.max_requests:
                raise RuntimeError('quota: outbound request limit reached')
            if self.d['tokens'] + self.d['reserved_tokens_inflight'] + est_reserved_tokens > self.max_tokens:
                raise RuntimeError('quota: token budget reached')
            self.d['reserved_requests_inflight'] += 1
            self.d['reserved_tokens_inflight'] += est_reserved_tokens
            self.d['requests'] += 1
            r = self.d['by_role'].setdefault(role, {'requests': 0, 'tokens': 0})
            r['requests'] += 1
            import time
            if not self.d.get('t0_epoch'):
                self.d['t0_epoch'] = time.time()
                self.d['t0_iso'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            self._save()
            return self.d['requests']

    def end(self, role, est_reserved_tokens, used_tokens):
        with self.lock:
            self.d['reserved_requests_inflight'] = max(0, self.d['reserved_requests_inflight'] - 1)
            self.d['reserved_tokens_inflight'] = max(0, self.d['reserved_tokens_inflight'] - est_reserved_tokens)
            self.d['tokens'] += int(used_tokens)
            self.d['by_role'].setdefault(role, {'requests': 0, 'tokens': 0})['tokens'] += int(used_tokens)
            self._save()

    def snapshot(self):
        with self.lock:
            d = json.loads(json.dumps(self.d))
        return d


def est_tokens(payload):
    b = json.dumps(payload, ensure_ascii=False)
    pt = len(b) // 4  # conservative prompt estimate (chars/4)
    return pt + int(payload.get('body', {}).get('max_tokens', 0))
