#!/usr/bin/env python3
"""Isolated Flash diagnostics; default is offline. Never runs the evolver or opens test data."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
import urllib.error
import urllib.request

import qwen_stream_patch

ROOT = Path(__file__).resolve().parents[1]
SKILLOPT = Path('/data/zhuldz/skillopt')
BASE = 'https://aimpapi.midea.com/t-aigc/aimp-glm/v1'
MODEL = 'volcengine-deepseek-v4.1-flash'
QIDS = ('202601:45', '202512:51')
ORIGINAL = 'Think step by step, then provide your final answer inside <answer>...</answer> tags.'
CONCISE = ('Choose the correct option; a complete proof is not required. '
           'Provide your final answer inside <answer>...</answer> tags.')
SSE_HEADERS = {'content-type', 'date', 'x-request-id', 'x-trace-id', 'x-correlation-id'}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def make_request(messages, *, thinking, optimizer=False):
    template = {'thinking': thinking}
    if thinking:
        template['reasoning_effort'] = 5
    return {'model': MODEL, 'messages': messages, 'max_tokens': 2048 if optimizer else 32768,
            'temperature': 0.8 if optimizer else 0.3, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': template}


def cases():
    sys.path[:0] = [str(ROOT), str(ROOT / 'rl/train/verl1/skill_evolution/runf_lib'), str(SKILLOPT)]
    import skill_evolver_math_f as evolver
    import tf_global_v2_math as math

    s0 = (ROOT / 'outputs/xmodel/evolution_tree_v41flash_think/blobs/68571cb2a6.md').read_text()
    frozen = Path(math.S0_DEFAULT).read_text()
    assert s0.strip() == frozen.strip(), 'S0 no longer matches the historic blob'
    items = {str(x['id']): x for x in math.load_split(evolver.SPLIT_DEFAULT, 'val', shuffle_seed=0)}
    result = []
    for qid in QIDS:
        item = items[qid]
        user = {'role': 'user', 'content': math._build_user(item)}
        formal = math._build_system(s0)
        assert formal.count(ORIGINAL) == 1
        for arm, system in [('A', math._build_system('')), ('B', formal),
                            ('C', formal.replace(ORIGINAL, CONCISE)), ('D', formal)]:
            messages = [{'role': 'system', 'content': system}, user]
            payload = make_request(messages, thinking=arm != 'D')
            if arm == 'D':
                payload['reasoning_effort'] = 'none'
            result.append((qid.replace(':', '-') + '-' + arm, payload, item))
    # The original reasoning excerpt was not archived. Freeze one reconstructed Hypotheses
    # edit with an explicit missing-excerpt marker; both arms receive identical messages.
    qid = '202512:51'  # a documented 32K truncation; not asserted to be in the historical Hypotheses subset
    item = items[qid]
    _, parent_slots = evolver.facet_decompose(s0)
    facet = 'Hypotheses'
    diag = evolver.make_diagnostics([{'item': item, 'id': qid, 'pred': '',
        'correct': item['correct_choice']['label'],
        'response_excerpt': '[Archived observation: finish=length; content empty; raw reasoning unavailable.]'}])
    prompt = evolver.FACET_EDIT_PROMPT.format(facet=facet, slot_body=parent_slots[facet], diagnostics=diag)
    messages = [{'role': 'system', 'content': evolver.FACET_EDIT_SYSTEM}, {'role': 'user', 'content': prompt}]
    for thinking in (True, False):
        result.append(('optimizer-' + ('on' if thinking else 'off'),
                       make_request(messages, thinking=thinking, optimizer=True), None))
    return result, (evolver, math, s0, parent_slots, facet)


def glm_active():
    """Conservative local guard for the known GLM cross-model launcher; not a distributed lock."""
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = p.read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(a.endswith(b'/runF_crossmodel_launch.sh') or a == b'runF_crossmodel_launch.sh' for a in args):
            if b'glm-5.2' in args:
                return p.parent.name
    return None


def events(raw):
    """Decode SSE data frames independently of the production line-oriented parser."""
    parts = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line:
            if parts:
                data = b'\n'.join(parts)
                yield line_no, data
                parts = []
        elif line.startswith(b'data:'):
            data = line[5:]
            parts.append(data[1:] if data.startswith(b' ') else data)
    if parts:
        yield len(raw.splitlines()), b'\n'.join(parts)


def summarize(raw, timings):
    content, reasoning, alternate = [], [], []
    first_content = None
    content_arrivals = []
    finish = usage = None
    ids, models, fingerprints = set(), set(), set()
    errors = []
    done = False
    for line_no, data in events(raw):
        if data == b'[DONE]':
            done = True
            break
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeError):
            errors.append(f'malformed SSE data ending at line {line_no}')
            continue
        if 'error' in obj:
            errors.append(f'error event at line {line_no}')
        for key, target in [('id', ids), ('model', models), ('system_fingerprint', fingerprints)]:
            if isinstance(obj.get(key), str):
                target.add(obj[key])
        if obj.get('usage') is not None:
            usage = obj['usage']
        for choice in obj.get('choices') or []:
            if choice.get('index', 0) != 0:
                continue
            delta = choice.get('delta') or {}
            if delta.get('content'):
                elapsed = timings[line_no - 1]
                if first_content is None:
                    first_content = elapsed
                content.append(delta['content'])
                content_arrivals.append(elapsed)
            if delta.get('reasoning_content'):
                reasoning.append(delta['reasoning_content'])
            if delta.get('reasoning'):
                alternate.append(delta['reasoning'])
            finish = choice.get('finish_reason') or finish
    with patch.object(qwen_stream_patch.urllib.request, 'urlopen', return_value=io.BytesIO(raw)):
        try:
            legacy = qwen_stream_patch._stream_post(BASE + '/chat/completions', {}, {}, 1)
        except RuntimeError:
            legacy = None
    msg = legacy['choices'][0]['message'] if legacy else {}
    c, r = ''.join(content), ''.join(reasoning)
    return {'content': c, 'reasoning_content': r, 'alternate_reasoning': ''.join(alternate),
            'visible_think_boundary': any(tag in t for t in (c, r, ''.join(alternate)) for tag in ('<think>', '</think>')),
            'finish_reason': finish, 'usage': usage, 'first_content_seconds': first_content,
            'content_chunks': list(zip(content, content_arrivals)),
            'done': done, 'stream_errors': errors, 'ids': sorted(ids), 'models': sorted(models),
            'system_fingerprints': sorted(fingerprints), 'legacy_response': legacy,
            'legacy_fields_match': bool(legacy is not None and msg.get('content') == c
                and msg.get('reasoning_content', '') == r and legacy.get('usage') == usage
                and legacy['choices'][0].get('finish_reason') == finish)}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def capture(folder, payload, key):
    req = urllib.request.Request(BASE + '/chat/completions',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), method='POST',
        headers={'Authorization': f'Bearer {key}', 'AIGC-USER': 'zhuldz',
                 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    start = time.monotonic()
    meta = {}
    times = []
    with (folder / 'response.sse').open('wb') as raw_file, (folder / 'arrival.jsonl').open('w') as time_file:
        try:
            with urllib.request.build_opener(NoRedirect).open(req, timeout=1800) as response:
                meta = {'http_status': response.status,
                        'headers': {k.lower(): v for k, v in response.headers.items() if k.lower() in SSE_HEADERS}}
                dump(folder / 'http.json', meta)
                for line in response:
                    elapsed = round(time.monotonic() - start, 6)
                    raw_file.write(line)
                    raw_file.flush()
                    times.append(elapsed)
                    time_file.write(json.dumps({'line': len(times), 'elapsed_seconds': elapsed}) + '\n')
                    time_file.flush()
        except urllib.error.HTTPError as exc:
            meta = {'http_status': exc.code, 'transport_error': type(exc).__name__}
            (folder / 'http-error.bin').write_bytes(exc.read())
        except (OSError, urllib.error.URLError) as exc:
            meta['transport_error'] = type(exc).__name__
    meta['elapsed_seconds'] = round(time.monotonic() - start, 6)
    dump(folder / 'http.json', meta)
    result = summarize((folder / 'response.sse').read_bytes(), times)
    result.update(meta)
    return result


def assess(result, item, dependencies):
    evolver, math, s0, parent_slots, facet = dependencies
    text = result['content']
    valid_stream = ('transport_error' not in result and not result['stream_errors']
                    and result['finish_reason'] in {'stop', 'length'})
    result['scoreable_stream'] = valid_stream
    if item is not None:
        ev = math.math_evaluate(text, item['correct_choice'], item['choices'])
        valid_label = ev['predicted_label'] in {str(c['label']).upper() for c in item['choices']}
        result['completed'] = valid_label if valid_stream else None
        result['correct'] = bool(ev['em']) if valid_stream else None
        result['predicted_label'] = ev['predicted_label']
        result['correct_label'] = ev['correct_label']
        # SSE exposes chunk arrival, not token timestamps. Record the arrival of the
        # chunk containing the eventual label (and whether it is in canonical tags).
        label_start = None
        position = 0
        tags = list(re.finditer(r'<answer>\s*([^\s<]+)\s*</answer>', text, re.I))
        if valid_stream and valid_label:
            if tags and tags[-1].group(1).upper() == ev['predicted_label']:
                label_start = tags[-1].start(1)
            elif text.strip().upper().rstrip('.):') == ev['predicted_label']:
                label_start = len(text) - len(text.lstrip())
        result['first_final_label_chunk_seconds'] = None
        if label_start is not None:
            for fragment, arrival in result['content_chunks']:
                position += len(fragment)
                if position > label_start:
                    result['first_final_label_chunk_seconds'] = arrival
                    break
    else:
        clean = evolver.clean_skill(text, s0)
        slots, guard = evolver.facet_edit_guard(parent_slots, facet, clean)
        result['completed'] = bool(text.strip() and result['finish_reason'] == 'stop') if valid_stream else None
        result['guard_pass'] = guard if valid_stream else None
        result['changed'] = slots[facet].strip() != parent_slots[facet].strip() if valid_stream and guard else None
        result['usable_edit'] = bool(result['completed'] and guard and result['changed']) if valid_stream else None
        result['edited_candidate'] = slots[facet] if valid_stream and guard else None
    return result


def selftest():
    raw = (b'data: {"id":"mock","choices":[{"index":0,"delta":{"reasoning_content":"thought"}}]}\n\n'
           b'data: {"choices":[{"index":0,"delta":{"content":"<answer>"}}]}\n\n'
           b'data: {"choices":[{"index":0,"delta":{"content":"B</answer>"},"finish_reason":"stop"}]}\n\n'
           b'data: {"choices":[],"usage":{"completion_tokens":12}}\n\ndata: [DONE]\n\n')
    result = summarize(raw, list(range(len(raw.splitlines()))))
    assert result['legacy_fields_match'] and result['done'] and result['finish_reason'] == 'stop'
    assert result['reasoning_content'] == 'thought' and result['content'] == '<answer>B</answer>'
    assert result['first_content_seconds'] == 3 and result['usage']['completion_tokens'] == 12
    alt = b'data: {"choices":[{"delta":{"reasoning":"alt"},"finish_reason":"length"}]}\n\n'
    result = summarize(alt, [0, 1])
    assert result['alternate_reasoning'] == 'alt' and not result['content'] and not result['reasoning_content']
    multi = b'data: {"choices":\ndata: [{"delta":{"content":"B"},"finish_reason":"stop"}]}\n\n'
    result = summarize(multi, [1, 2, 3])
    assert result['content'] == 'B' and not result['legacy_fields_match']
    print('SSE fixtures passed (normal, alternate field, multiline)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--allow-active-glm', action='store_true', help='Permit one Flash request at a time alongside GLM')
    args = parser.parse_args()
    selftest()
    plan, deps = cases()
    assert len(plan) == 10
    for index in (0, 4):
        (_, a, _), (_, b, _), (_, c, _), (_, d, _) = plan[index:index + 4]
        same = lambda p, q, skip: {k: v for k, v in p.items() if k not in skip} == {k: v for k, v in q.items() if k not in skip}
        assert same(a, b, {'messages'}) and same(b, c, {'messages'})
        assert same(b, d, {'chat_template_kwargs', 'reasoning_effort'})
        assert a['messages'][-1] == b['messages'][-1] == c['messages'][-1]
        assert b['messages'][0]['content'].replace('## Skill\n' + deps[2].strip() + '\n\n', '', 1) == a['messages'][0]['content']
        assert b['messages'][0]['content'].replace(ORIGINAL, CONCISE) == c['messages'][0]['content']
        assert d['chat_template_kwargs'] == {'thinking': False} and d['reasoning_effort'] == 'none'
    assert plan[-1][1]['messages'] == plan[-2][1]['messages']
    for name, payload, _ in plan:
        print(name, payload['max_tokens'], payload['temperature'], payload['chat_template_kwargs'],
              hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12], flush=True)
    if not args.live:
        return
    if args.out is None or not args.out.resolve().is_relative_to(ROOT / 'outputs'):
        parser.error('--live requires --out under project outputs/')
    if not args.allow_active_glm and (pid := glm_active()):
        raise SystemExit(f'Deferred: GLM launcher PID {pid} is active; zero API requests sent.')
    import yaml
    key = yaml.safe_load((ROOT / 'configs/models_aimp.local.yaml').read_text())['providers']['glm-5.2']['api_key']
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, payload, item in plan:
        if not args.allow_active_glm and (pid := glm_active()):
            raise SystemExit(f'Stopped before {name}: GLM launcher PID {pid} is active.')
        folder = args.out / name
        if (folder / 'result.json').is_file():
            if json.loads((folder / 'request.json').read_text())['payload'] != payload:
                raise SystemExit(f'Cannot resume {name}: frozen payload differs.')
            continue
        folder.mkdir(mode=0o700, exist_ok=False)  # never silently retry an interrupted/quota-consuming arm
        dump(folder / 'request.json', {'url': BASE + '/chat/completions', 'payload': payload, 'case': name})
        result = assess(capture(folder, payload, key), item, deps)
        dump(folder / 'result.json', result)
        print(name, {k: result.get(k) for k in ('http_status', 'finish_reason', 'completed',
              'correct', 'usable_edit', 'guard_pass', 'first_content_seconds',
              'first_final_label_chunk_seconds', 'usage', 'legacy_fields_match')}, flush=True)
        if not result['scoreable_stream']:
            raise SystemExit(f'Stopped after {name}: invalid stream; inspect saved raw evidence before continuing.')


if __name__ == '__main__':
    main()
