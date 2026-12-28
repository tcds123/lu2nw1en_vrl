#!/usr/bin/env python3
"""Flash (DeepSeek-V4-Flash, Thinking OFF) transport for the C0 experiment.

- Credentials: configs/models_aimp_flash_newgw.local.yaml (gitignored), read at runtime, never logged.
- Route fixed to the dedicated Flash gateway; model echo must be exactly `deepseek_v4`.
- Temperature is taken from the request body (solver 0.0, editor 0.3 / rewrite slots 0.7-0.9).
  There is NO solver-only T=0 assertion here; instead callers assert their own role temps.
- Thinking OFF: request carries reasoning_effort='none'; the response MUST NOT contain any
  reasoning channel or reasoning_tokens > 0 (otherwise an identity receipt is returned).
- Streaming SSE parse with diag_flash_native_thinking.parse (same as accepted nonempty protocol).
- Retries: only recoverable transport failures (HTTP 429/5xx, connection errors, timeouts, SSE
  truncated). 4xx auth/config errors raise FatalFlash. Each logical call can be re-sent at most 2 extra
  times (attempts 1..3) — re-sends go through the same ledger key with attempt k and are counted
  as outbound requests in quota.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib import request as _req

import fc_contract as C

sys_paths = str(C.CODE)
import sys  # noqa: E402

sys.path.insert(0, sys_paths)
import diag_flash_native_thinking as SSE  # noqa: E402


class FatalFlash(RuntimeError):
    pass


class FlashRate:
    """Token-bucket rate limiter shared by threads (dynamic concurrency)."""

    def __init__(self, rpm=8.0, burst=2):
        self.rate = rpm / 60.0
        self.cap = max(1, burst)
        self.tokens = float(self.cap)
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self):
        while True:
            with self.lock:
                t = time.monotonic()
                self.tokens = min(self.cap, self.tokens + (t - self.last) * self.rate)
                self.last = t
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(max(wait, 0.05))

    def set_rate(self, rpm, burst=None):
        with self.lock:
            self.rate = rpm / 60.0
            if burst:
                self.cap = max(1, burst)


def load_creds(path=None):
    import yaml
    p = Path(path or C.FLASH_CREDS)
    try:
        d = yaml.safe_load(p.read_text(encoding='utf-8'))
    except Exception as e:
        raise FatalFlash(f'flash credential file unavailable: {type(e).__name__}')
    prov = (d or {}).get('providers', {}).get('deepseek-v4-flash')
    if not isinstance(prov, dict) or not prov.get('api_key'):
        raise FatalFlash('deepseek-v4-flash provider entry missing or empty key')
    base = str(prov.get('base_url') or '').rstrip('/')
    if base != C.FLASH_ROUTE:
        raise FatalFlash(f'flash base_url mismatch: {base}')
    return {'api_key': str(prov['api_key']), 'base_url': base,
            'aigc_user': str(prov.get('aigc_user') or os.environ.get('QWEN_CHAT_AIGC_USER') or '')}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class FlashTransport:
    def __init__(self, quota: C.Quota, rpm=8.0, timeout=600.0, creds=None):
        self.quota = quota
        self.rate = FlashRate(rpm)
        self.timeout = timeout
        self.creds = creds or load_creds()
        self.opener = urllib.request.build_opener(NoRedirect)
        self.url = self.creds['base_url'] + '/chat/completions'

    # -------- receipt check (identity + thinking OFF)
    def check_receipt(self, raw: bytes, want_model=C.FLASH_WIRE_MODEL):
        meta, channels = SSE.parse(raw, True)
        models = set()
        for data in SSE.sse_data(raw):
            if data == '[DONE]':
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get('model'):
                models.add(obj['model'])
        usage = meta.get('usage') or {}
        extras = usage.get('completion_tokens_details') or {}
        if any(channels.get(k) for k in ('reasoning', 'reasoning_content', 'reasoning_text')):
            return {'infra': 'response_identity', 'detail': 'Flash returned reasoning content in OFF mode'}
        if usage.get('reasoning_tokens', 0) or extras.get('reasoning_tokens', 0):
            return {'infra': 'response_identity', 'detail': 'Flash returned reasoning_tokens in OFF mode'}
        if models != {want_model}:
            return {'infra': 'response_identity', 'detail': f'model echo {sorted(models)} != {want_model}'}
        if not meta.get('done') or meta.get('parse_errors') or meta.get('finish_reason') not in ('stop', 'length'):
            return {'infra': 'response_identity', 'detail': 'Flash invalid or incomplete SSE'}
        return {'model': want_model, 'content': channels.get('content', ''), 'finish_reason': meta['finish_reason'],
                'usage': usage, 'reasoning_content': '', 'gateway_response_id': meta.get('response_id'),
                'http_status': 200}

    def _post_once(self, body, attempt_timeout):
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.creds['api_key']}
        if self.creds.get('aigc_user'):
            headers['AIGC-USER'] = self.creds['aigc_user']
        rq = _req.Request(self.url, data=data, headers=headers, method='POST')
        t0 = time.time()
        try:
            with self.opener.open(rq, timeout=attempt_timeout) as res:
                ct = (res.headers.get('Content-Type') or '').lower()
                raw = res.read(16_000_000)
                if 'text/event-stream' not in ct:
                    return {'ok': False, 'kind': 'non_sse', 'raw': raw[:2000], 'latency': time.time() - t0}
                return {'ok': True, 'kind': 'sse', 'raw': raw, 'latency': time.time() - t0}
        except urllib.error.HTTPError as ex:
            try:
                body = ex.read()[:2000]
            except Exception:
                body = b''
            return {'ok': False, 'kind': 'http', 'status': ex.code, 'body': body, 'latency': time.time() - t0,
                    'retry_after': ex.headers.get('Retry-After') if ex.headers else None}
        except (OSError, TimeoutError, urllib.error.URLError) as ex:
            return {'ok': False, 'kind': 'net', 'err': f'{type(ex).__name__}: {str(ex)[:200]}', 'latency': time.time() - t0}

    def call(self, key, payload, max_attempts=3):
        """Send one logical call (payload['body'] already complete). Returns receipt dict."""
        body = payload['body']
        if body.get('model') != C.FLASH_WIRE_MODEL:
            raise FatalFlash('wire model must be deepseek_v4')
        if payload.get('route') != C.FLASH_ROUTE:
            raise FatalFlash('route mismatch')
        reserved = C.est_tokens(payload)
        role = payload.get('role', '?')
        last = None
        for attempt in range(1, max_attempts + 1):
            self.rate.acquire()
            self.quota.begin(role, reserved)
            out = self._post_once(body, self.timeout)
            if out['ok']:
                rec = self.check_receipt(out['raw'])
                u = rec.get('usage') or {}
                used = int(u.get('prompt_tokens', 0) or 0) + int(u.get('completion_tokens', 0) or 0)
                if not used:
                    used = reserved
                self.quota.end(role, reserved, used)
                rec['_latency_s'] = round(out['latency'], 2)
                rec['_attempt'] = attempt
                rec['_key'] = key
                return rec
            # failed outbound request: charge conservative estimate
            self.quota.end(role, reserved, reserved)
            if out['kind'] == 'http':
                st = out['status']
                if st in (401, 403, 404, 400):
                    raise FatalFlash(f'HTTP {st} for {key}: {out["body"][:200]!r}')
                last = {'infra': f'HTTP {st}', 'model': None, 'finish_reason': None, 'usage': None, '_key': key}
                # 429/5xx: backoff with Retry-After
                if attempt < max_attempts:
                    wait = 5.0 * (2 ** (attempt - 1))
                    ra = out.get('retry_after')
                    if ra:
                        try:
                            wait = max(wait, float(ra))
                        except ValueError:
                            pass
                    time.sleep(wait)
                    continue
            elif out['kind'] == 'non_sse':
                last = {'infra': 'non_sse', 'model': None, 'finish_reason': None, 'usage': None, '_key': key}
                if attempt < max_attempts:
                    time.sleep(3.0); continue
            else:
                last = {'infra': out['err'], 'model': None, 'finish_reason': None, 'usage': None, '_key': key}
                if attempt < max_attempts:
                    time.sleep(5.0 * (2 ** (attempt - 1))); continue
        return last
