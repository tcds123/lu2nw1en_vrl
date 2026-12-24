"""Stage 5 live GLM transport + live manifest builder (new version; frozen v1 untouched).

Only used for the authorized 22-call small-batch protocol validation.
- Credentials are read from configs/models_aimp.local.yaml (gitignored) at run time,
  held in memory only, never written to code/logs/receipts.
- Live transport replicates the historical GLM wire: POST <base_url>/chat/completions,
  headers Content-Type/Authorization/AIGC-USER, body {model, messages, stream, temperature,
  max_tokens, chat_template_kwargs:{enable_thinking:false}}, SSE aggregation (content,
  reasoning_content, finish_reason, usage, model echo).
- HTTP 4xx/5xx and transport errors map to explicit receipt statuses; a request that was
  sent but produced no receipt is recorded as reserved (ambiguous) and is NOT retried.
- Attempts / reserved-token / wall-clock caps are enforced by stage5_run.Journal (see
  live_run) plus an exchange guard in this module.
"""
from __future__ import annotations

import re

import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CRED_FILE = REPO / 'configs/models_aimp.local.yaml'
BASE_URL = 'https://aimpapi.midea.com/t-aigc/aimp-glm/v1'
MODEL = 'glm-5.2'
RESPONSE_MODELS = ['glm-5.2']
AIGC_USER = 'midea'


class LiveConfigError(RuntimeError):
    """Credentials/route unavailable; live run must not start."""


class LiveStop(Exception):
    """Stop condition triggered during the live small batch."""


def load_credentials(path=CRED_FILE):
    """Read the GLM provider entry from the local (gitignored) credential file.

    Returns dict with base_url/model/api_key/aigc_user. Never logs the key.
    """
    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except Exception as e:  # noqa
        raise LiveConfigError(f'credential file unavailable: {type(e).__name__}') from None
    prov = (data or {}).get('providers', {}).get(MODEL)
    if not isinstance(prov, dict):
        raise LiveConfigError('glm-5.2 provider entry missing')
    key = str(prov.get('api_key') or '').strip()
    if not key:
        raise LiveConfigError('glm-5.2 api_key empty')
    return {
        'base_url': str(prov.get('base_url') or BASE_URL).rstrip('/'),
        'model': str(prov.get('model') or MODEL),
        'api_key': key,
        'aigc_user': str(prov.get('aigc_user') or AIGC_USER),
    }


def _stream_post(url, payload, headers, timeout):
    """SSE POST mirroring scripts/qwen_stream_patch.py; returns aggregated dict."""
    req = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers=headers, method='POST')
    content, reasoning = [], []
    finish_reason = None
    usage = None
    model = payload.get('model')
    created = None
    n_chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                if not raw:
                    continue
                line = raw.decode('utf-8', errors='replace').strip()
                if not line:
                    continue
                if line.startswith('data:'):
                    line = line[5:].strip()
                if line == '[DONE]':
                    break
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n_chunks += 1
                if obj.get('model'):
                    model = obj.get('model')
                if obj.get('created'):
                    created = obj.get('created')
                if obj.get('usage'):
                    usage = obj.get('usage')
                choices = obj.get('choices') or []
                if not choices:
                    continue
                ch = choices[0]
                delta = ch.get('delta') or {}
                if delta.get('content'):
                    content.append(delta['content'])
                if delta.get('reasoning_content'):
                    reasoning.append(delta['reasoning_content'])
                if ch.get('finish_reason'):
                    finish_reason = ch['finish_reason']
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', errors='replace')
        raise LiveHttpError(e.code, body[:500]) from None
    except urllib.error.URLError as e:
        raise LiveTransportError(str(e)) from None
    if n_chunks == 0:
        raise LiveTransportError('empty SSE stream')
    return {
        'id': f'chatcmpl-stream-{n_chunks}', 'object': 'chat.completion',
        'created': created or 0, 'model': model,
        'choices': [{'index': 0,
                     'message': {'role': 'assistant', 'content': ''.join(content),
                                 **({'reasoning_content': ''.join(reasoning)} if reasoning else {})},
                     'finish_reason': finish_reason}],
        **({'usage': usage} if usage is not None else {}),
        '_n_chunks': n_chunks,
    }


class LiveHttpError(Exception):
    def __init__(self, status, body):
        super().__init__(f'HTTP {status}')
        self.status = status
        self.body = body


class LiveTransportError(Exception):
    pass


def make_transport(creds, *, timeout=600.0):
    """Build a stage5_run-compatible transport(key, payload) -> response dict.

    payload: {route, role, qid, round, slot, parent_sha256, prompt_skill_sha256, attempt, body}
    Returns the aggregated response dict (model echo, finish_reason, usage, content,
    reasoning_content). Raises LiveHttpError / LiveTransportError on failure; the caller
    (Journal) records the exception as an infra receipt via RemoteFailure mapping.
    """
    url = creds['base_url'] + '/chat/completions'
    headers = {'Content-Type': 'application/json',
               'Authorization': 'Bearer ' + creds['api_key'],
               'AIGC-USER': creds['aigc_user']}

    def transport(key, payload):
        body = dict(payload['body'])
        if body.get('model') != creds['model']:
            raise LiveConfigError(f'body model {body.get("model")} != configured {creds["model"]}')
        t0 = time.time()
        out = _stream_post(url, body, headers, timeout)
        out['_latency_s'] = round(time.time() - t0, 2)
        # flatten the OpenAI-shaped aggregate into the stage5 receipt fields
        # (model / content / reasoning_content / finish_reason / usage)
        ch = (out.get('choices') or [{}])[0]
        msg = ch.get('message') or {}
        return {
            'content': msg.get('content'),
            'reasoning_content': msg.get('reasoning_content'),
            'model': out.get('model'),
            'finish_reason': ch.get('finish_reason'),
            'usage': out.get('usage'),
            '_latency_s': out['_latency_s'],
            '_n_chunks': out.get('_n_chunks'),
            'raw': out,
        }
    return transport


def validate_live_manifest(m):
    """Hard caps for the authorized 22-call small batch; raise on any violation."""
    if m.get('mode') != 'live-glm-smallbatch':
        raise LiveStop('wrong mode')
    if m.get('paid_authorized') is not True:
        raise LiveStop('paid_authorized must be explicitly true')
    if m.get('model') != 'glm-5.2' or m.get('route') != BASE_URL:
        raise LiveStop('route/model must be the authorized GLM gateway')
    if m.get('max_attempts') != 32:
        raise LiveStop('max_attempts must equal 32')
    if m.get('max_reserved_tokens', 0) > 2_000_000:
        raise LiveStop('max_reserved_tokens > 2,000,000')
    if m.get('output_cap_tokens', 0) > 205_704:
        raise LiveStop('output_cap_tokens > 205,704')
    if m.get('wall_seconds', 0) > 1800:
        raise LiveStop('wall_seconds > 30 min')
    return m


def build_live_manifest(*, run_id='stage5-smallbatch-20261216', inputs_hashes,
                        legacy_sha256, round_qids_single=None, a1_system):
    """Live manifest for the small batch: 2 Train qids, 22 logical calls, hard caps."""
    m = {
        'mode': 'live-glm-smallbatch',
        'paid_authorized': True,
        'run_id': run_id,
        'arm': 'A1',
        'model': MODEL,
        'route': BASE_URL,
        'response_models': RESPONSE_MODELS,
        'inputs': inputs_hashes,
        'round_qids': [list(round_qids_single), list(round_qids_single)],
        'max_attempts': 32,
        'max_reserved_tokens': 2_000_000,
        'output_cap_tokens': 205_704,
        'wall_seconds': 1800,
        'framing_reserve': 1000,
        'solver_system_template': None,  # filled from stage5_appsplus_prod
        'hint_mode': 'generic',
        'a1_system': dict(a1_system),
        'legacy_sha256': list(legacy_sha256),
        'role_caps': _role_caps(),
        'smallbatch': {'scope': 'SMALLBATCH_22_EXECUTION_SCOPE.md',
                       'logical_calls': 22, 'qids': list(round_qids_single)},
    }
    return m


def _role_caps():
    import sys as _sys
    _sys.path.insert(0, str(HERE))
    import stage5_run as R
    return {k: v[0] for k, v in R.ROLE.items()}


def strip_json_fence(text):
    """Accept pure JSON or a single standard Markdown ```json / ``` fence."""
    if not isinstance(text, str):
        return text
    t = text.strip()
    if t.startswith('```'):
        m = re.match(r'^```[A-Za-z0-9_-]*\s*\n(.*?)\n?```\s*$', t, re.S)
        if m:
            return m.group(1).strip()
    return t


def parse_json_lenient(text):
    """json.loads that tolerates one Markdown ```json fence; else raises JSONDecodeError."""
    return json.loads(strip_json_fence(text))


def a1_merge_lenient(evidence, old, call):
    """Same validation as stage5_run.a1_merge, but accepts a single ```json fence."""
    import stage5_run as R
    from stage5_knowledge_mock import Decision, check_decisions
    prompt = R.canonical({'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, '
                                  'reason, optional knowledge_id/representative_id. Deduplicate only equivalent '
                                  'trigger, scope and behavior; mark uncertain cases unknown.',
                          'evidence': [__import__('dataclasses').asdict(e) | {'evidence_id': e.evidence_id}
                                       for e in evidence],
                          'prior': old})
    known = {d['evidence_id']: Decision(**d) for d in old}
    try:
        raw = parse_json_lenient(R.get_text(call('merge', prompt)))
        if not isinstance(raw, list):
            raise ValueError('invalid merge shape')
        decisions = tuple(Decision(**row) for row in raw)
        all_decisions = check_decisions(evidence, decisions, known)
        keep = [d for d in all_decisions.values() if d.disposition == 'retained']
        if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
            raise ValueError('duplicate IDs or pool cap exceeded')
        return all_decisions, None
    except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        return check_decisions(evidence, tuple(Decision(x.evidence_id, 'unknown', 'invalid merge output')
                                               for x in evidence), known), type(e).__name__
