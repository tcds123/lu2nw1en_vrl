"""Stage 5.1 runner. Entry is offline/fake-transport only until separately authorized.

No legacy launcher import, no Test split, and no network transport implementation.
"""
import ast
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3

from stage5_knowledge_mock import (Clause, Decision, Evidence, Patch, Skill,
                                   apply_patches, check_decisions, digest)

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / 'rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py'
TEMPLATES = ROOT / 'experience/templates.py'
ROLE = {'rewrite': (4096, None), 'train': (16384, 0.), 'parent': (16384, 0.),
        'distill': (1500, .3), 'merge': (2000, .3), 'compose': (4096, .3),
        'gate': (16384, 0.), 'audit': (16384, 0.), 'skillopt': (16384, 0.),
        'ablation': (16384, 0.), 'audit_s0': (16384, 0.)}
TEMP = (.7, .8, .9, .7)
INPUTS = ('train.json', 'gate.json', 's0.md')


class StopRun(RuntimeError):
    """Fail closed; not a model-side failure or a legacy fallback."""


class RemoteFailure(Exception):
    """Known terminal transport failure; no retry in this runner revision."""


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def hashed(data):
    return sha256(data).hexdigest()


def legacy_functions(engine_bytes, templates_bytes, llm):
    """Reuse the original function bodies without executing module imports or main."""
    tree = ast.parse(engine_bytes)
    names = {'distill_experiences', 'merge_experiences', 'compose_global_skill', 'extract_experiences',
             'clean_skill_text', 'make_rewriter_user', 'REWRITER_SYSTEM'}
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names) or
             (isinstance(n, ast.Assign) and len(n.targets) == 1 and
              isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'REWRITER_SYSTEM')]
    if len(nodes) != len(names):
        raise StopRun('legacy function set drifted')
    templates = ast.parse(templates_bytes)
    safe_templates = {}
    for node in templates.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in {'GROUP_ADVANTAGE_TEMPLATE', 'CROSS_PROBLEM_MERGE_TEMPLATE'}:
                safe_templates[key] = ast.literal_eval(node.value)
    if len(safe_templates) != 2:
        raise StopRun('missing legacy templates')
    env = {'llm': llm, 're': re, **safe_templates}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(LEGACY), 'exec'), env)
    return env


def read_inputs(directory, manifest):
    """Explicit regular files only; no caller-supplied split paths or symlinks."""
    directory = Path(directory).absolute()
    if any(x.lower() in {'test', 'tests'} for x in directory.parts) or directory.resolve() != directory:
        raise StopRun('unsafe intake directory')
    values = {}
    for name in INPUTS:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise StopRun(f'not a regular intake file: {name}')
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as f:
            data = f.read()
        if hashed(data) != manifest['inputs'][name]:
            raise StopRun(f'input hash mismatch: {name}')
        values[name] = data.decode('utf-8') if name.endswith('.md') else json.loads(data)
    return values


def parse_skill(text):
    """Preserve exact source bytes; first segment is protected document header."""
    slices = re.split(r'(?m)(?=^## )', text)
    if not slices or not slices[0].strip():
        raise StopRun('cannot parse original Skill header')
    return Skill(tuple(Clause(f's0/{i}', value) for i, value in enumerate(slices)))


def skill_from(rows):
    return Skill(tuple(Clause(**x) for x in rows))


def check_skill_hash(sk, expected, label):
    if sk.sha256 != expected:
        raise StopRun(f'committed {label} hash mismatch')
    return sk


def accepted_patch(parent, text, decisions, protected):
    doc = json.loads(text)
    if not isinstance(doc, dict) or set(doc) != {'parent_sha256', 'operations'} or not isinstance(doc['operations'], list):
        raise ValueError('expected patch document')
    patches = []
    for row in doc['operations']:
        if set(row) != {'action', 'sources', 'before_hashes', 'outputs', 'evidence_ids', 'reason', 'after_id'}:
            raise ValueError('patch keys differ from schema')
        out = tuple(Clause(**s) for s in row['outputs'])
        for c in out:
            if not re.fullmatch(r'[A-Za-z0-9_/-]+', c.clause_id):
                raise ValueError('invalid output ID')
            if (len(c.text.encode()) > 1600 or not c.text.endswith('\n') or
                    len(re.findall(r'(?m)^#{1,6} ', c.text)) != 1 or not c.text.startswith('## ')):
                raise ValueError('not one rendered section')
        patches.append(Patch(row['action'], tuple(row['sources']), tuple(row['before_hashes']),
                             out, tuple(row['evidence_ids']), row['reason'], row['after_id']))
    skill = apply_patches(parent, doc['parent_sha256'], tuple(patches), decisions, protected)
    if len(parse_skill(skill.render()).clauses) != len(skill.clauses):
        raise ValueError('patch changes section boundaries')
    return skill, patches


class Journal:
    def __init__(self, path, manifest, crash):
        self.crash = crash
        self.db_path = path
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, request TEXT NOT NULL,
            response TEXT, status TEXT NOT NULL, reserved_tokens INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS rounds(round INTEGER PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS round_stamps(round INTEGER PRIMARY KEY, ts TEXT NOT NULL);
        ''')
        old = self.db.execute("SELECT v FROM meta WHERE k='manifest'").fetchone()
        text = canonical(manifest)
        if old is None:
            self.db.execute('INSERT INTO meta VALUES(?,?)', ('manifest', text))
        elif old[0] != text:
            self.db.close()
            raise StopRun('cannot resume with changed manifest')
        self.manifest = manifest

    @property
    def spent(self):
        return self.db.execute("SELECT count(*) FROM calls WHERE status != 'voided'").fetchone()[0]

    def call(self, key, payload, transport):
        row = self.db.execute('SELECT request,response,status FROM calls WHERE id=?', (key,)).fetchone()
        encoded = canonical(payload)
        if row:
            if row[0] != encoded:
                raise StopRun(f'request identity drift: {key}')
            if row[2] == 'reserved':
                dec = self._manual_decision(key)
                if dec is None:
                    raise StopRun(f'ambiguous request {key}: charged once, no automatic replay')
                if dec['decision'] == 'abort':
                    raise StopRun(f'manual abort for {key}')
                if dec['decision'] == 'replay' and dec.get('status') == 'voided':
                    row = (encoded, None, 'voided')
                elif dec['decision'] == 'accept_infra':
                    r = self.db.execute('SELECT response FROM calls WHERE id=?', (key,)).fetchone()
                    return json.loads(r[0])
                else:
                    raise StopRun(f'manual decision state invalid for {key}')
            if row[2] == 'voided':
                return self._reissue(key, payload, transport)
            return json.loads(row[1])
        if self.spent >= self.manifest['max_attempts']:
            raise StopRun('attempt cap reached')
        # No trusted tokenizer/usage yet. Charge a conservative one-token-per-byte
        # input envelope plus framing reserve, then the full configured output cap.
        reserved = len(encoded.encode()) + self.manifest['framing_reserve'] + payload['body']['max_tokens']
        total = self.db.execute('SELECT coalesce(sum(reserved_tokens),0) FROM calls').fetchone()[0]
        if total + reserved > self.manifest['max_reserved_tokens']:
            raise StopRun('reserved-token cap reached')
        self.crash('before_reserve', key)
        self.db.execute('INSERT INTO calls VALUES(?,?,NULL,?,?)', (key, encoded, 'reserved', reserved))
        self.crash('after_reserve', key)
        try:
            response = transport(key, json.loads(encoded))
        except RemoteFailure as e:
            response = {'infra': str(e), 'model': None, 'finish_reason': None, 'usage': None}
        self.crash('after_transport', key)
        if not isinstance(response, dict):
            raise StopRun('invalid transport receipt')
        recorded = canonical(response)
        self.db.execute('UPDATE calls SET response=?,status=? WHERE id=?', (recorded, 'receipt', key))
        self.crash('after_receipt', key)
        return json.loads(recorded)

    def _manual_decision(self, key):
        try:
            import stage5_manual_recovery as M
            return M.apply_decision(self.db_path, key)
        except RuntimeError as e:
            raise StopRun(str(e))

    def _reissue(self, key, payload, transport):
        """Re-issue a voided (operator-confirmed unbilled) request once under a new key."""
        new_key = key + '#r2'
        row = self.db.execute('SELECT request,response,status FROM calls WHERE id=?', (new_key,)).fetchone()
        if row:
            return json.loads(row[1])
        self.crash('before_reserve', new_key)
        encoded = canonical(payload)
        reserved = len(encoded.encode()) + self.manifest['framing_reserve'] + payload['body']['max_tokens']
        self.db.execute('INSERT INTO calls VALUES(?,?,NULL,?,?)', (new_key, encoded, 'reserved', reserved))
        response = transport(new_key, json.loads(encoded))
        recorded = canonical(response)
        self.db.execute('UPDATE calls SET response=?,status=? WHERE id=?', (recorded, 'receipt', new_key))
        return json.loads(recorded)

    def artifact(self, key, value):
        old = self.db.execute('SELECT value FROM artifacts WHERE id=?', (key,)).fetchone()
        text = canonical(value)
        if old is not None and old[0] != text:
            raise StopRun(f'deterministic artifact changed: {key}')
        self.db.execute('INSERT OR IGNORE INTO artifacts VALUES(?,?)', (key, text))

    def commit(self, rnd, value):
        import time as _t
        stamp = _t.strftime('%Y-%m-%dT%H:%M:%SZ', _t.gmtime())
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('INSERT INTO rounds VALUES(?,?)', (rnd, canonical(value)))
            self.db.execute('INSERT OR IGNORE INTO round_stamps VALUES(?,?)', (rnd, stamp))
            self.crash('during_commit', str(rnd))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.crash('after_commit', str(rnd))


@contextmanager
def locked(path):
    fd = os.open(str(path) + '.lock', os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def solve(j, transport, evaluator, manifest, rnd, role, item, text, parent_hash, slot=None):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    response = request(j, transport, manifest, rnd, role, str(item['id']), parent_hash,
                       manifest['solver_system_template'].format(skill_section=section), item['solver_user'], slot)
    if not isinstance(response.get('content'), str) or response.get('infra'):
        return {'hard': None, 'soft': 0., 'reason': 'infra', 'response': response}
    result = evaluator(item, response['content'])
    if (result['hard'] not in (0, 1, None) or not 0 <= result['soft'] <= 1 or
            not isinstance(result['reason'], str)):
        raise StopRun('invalid judge status')
    return {**result, 'response': response}


def request(j, transport, m, rnd, role, qid, parent, system, user, slot=None):
    cap, temperature = ROLE[role]
    if role == 'rewrite':
        temperature = TEMP[slot]
    body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'temperature': temperature, 'max_tokens': cap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    key = f'{m["arm"]}/{rnd}/{role}/{qid}/{slot if slot is not None else "-"}'
    payload = {'route': m['route'], 'role': role, 'qid': qid, 'round': rnd, 'slot': slot,
               'parent_sha256': parent, 'prompt_skill_sha256': digest(system), 'attempt': 1, 'body': body}
    output = j.call(key, payload, transport)
    if not output.get('infra') and output.get('model') not in m['response_models']:
        raise StopRun(f'missing or mismatched model echo: {key}')
    return output


def get_text(result):
    if not isinstance(result.get('content'), str) or result.get('infra'):
        raise RemoteFailure('request returned no usable content')
    return result['content']


def a1_distill(m, rnd, qid, parent, variants, call):
    # Anchor to observed parent failure, and at least one real candidate hard rescue.
    if parent['hard'] != 0 or not parent['reason'].strip() or not isinstance(parent['response'].get('content'), str):
        anchored = []
    else:
        anchored = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
    prompt = canonical({'task': 'Return a JSON list, at most 3 records with slot, trigger, scope, recipe. '
                                'Return [] if no supported new knowledge. Use only allowed rescue slots.',
                        'qid': qid, 'parent_failure': parent['reason'], 'allowed_slots': anchored,
                        'rollouts': [{k: v[k] for k in ('slot','skill','hard','delta')} for v in variants]})
    try:
        raw = json.loads(get_text(call('distill', prompt)))
        if not isinstance(raw, list) or len(raw) > 3:
            raise ValueError('invalid distill shape')
        result = []
        for row in raw:
            if set(row) != {'slot','trigger','scope','recipe'} or row['slot'] not in anchored:
                raise ValueError('unanchored proposed experience')
            slot = row['slot']
            result.append(Evidence(m['run_id'], rnd, qid, f'A1/{rnd}/train/{qid}/{slot}', parent['reason'],
                                   digest(parent['response']['content']), f'A1/{rnd}/parent/{qid}/-',
                                   row['trigger'], row['scope'], row['recipe']))
        if len({e.evidence_id for e in result}) != len(result):
            raise ValueError('duplicate occurrence')
        return tuple(result), None
    except (RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        return (), type(e).__name__


def a1_merge(evidence, old, call):
    prompt = canonical({'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, '
                                'reason, optional knowledge_id/representative_id. Deduplicate only equivalent '
                                'trigger, scope and behavior; mark uncertain cases unknown.',
                        'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence],
                        'prior': old})
    known = {d['evidence_id']: Decision(**d) for d in old}
    try:
        raw = json.loads(get_text(call('merge', prompt)))
        if not isinstance(raw, list):
            raise ValueError('invalid merge shape')
        decisions = tuple(Decision(**row) for row in raw)
        all_decisions = check_decisions(evidence, decisions, known)
        keep = [d for d in all_decisions.values() if d.disposition == 'retained']
        if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
            raise ValueError('duplicate IDs or pool cap exceeded')
        return all_decisions, None
    except (RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        return check_decisions(evidence, tuple(Decision(x.evidence_id, 'unknown', 'invalid merge output')
                                               for x in evidence), known), type(e).__name__


def run(directory, db_path, manifest, *, offline_transport, evaluator, crash=lambda *_: None):
    """The sole Stage 5 execution path. No live mode; injected ports only."""
    m = manifest
    if (m.get('mode') != 'offline-fixture' or m.get('paid_authorized') is not False or
            m.get('model') != 'glm-5.2' or m.get('route') != 'fixture://glm' or m.get('arm') not in {'A0','A1'} or
            not m.get('response_models') or len(m['round_qids']) != 2 or set(m['inputs']) != set(INPUTS) or
            any(type(m[k]) is not int or m[k] <= 0 for k in ('max_attempts','max_reserved_tokens','framing_reserve'))):
        raise StopRun('only frozen offline fixtures are authorized')
    data = read_inputs(directory, m)
    train_rows, gate_rows = data['train.json'], data['gate.json']
    train, gate = ({str(x['id']): x for x in rows} for rows in (train_rows, gate_rows))
    if (len(train) != len(train_rows) or len(gate) != len(gate_rows) or not gate or set(train) & set(gate) or
            any(not re.fullmatch(r'[A-Za-z0-9_-]+', q) for q in set(train) | set(gate)) or
            any(len(r) != len(set(r)) or not r or set(r) - train.keys() for r in m['round_qids']) or
            len(m['round_qids'][0]) != len(m['round_qids'][1]) or
            any(type(x['s0_hard']) is not int or x['s0_hard'] not in (0, 1) for x in gate.values())):
        raise StopRun('invalid or overlapping Train/Gate IDs')
    engine, templates = LEGACY.read_bytes(), TEMPLATES.read_bytes()
    if m['legacy_sha256'] != [hashed(engine), hashed(templates)]:
        raise StopRun('legacy source hash mismatch')
    s0 = parse_skill(data['s0.md'])
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    db_path = Path(db_path).absolute()
    if (db_path.parent.resolve() != db_path.parent or db_path.is_symlink() or
            any(x.lower() in {'test','tests'} for x in db_path.parts)):
        raise StopRun('unsafe checkpoint location')
    with locked(db_path):
        fd = os.open(db_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        os.close(fd)
        j = Journal(db_path, m, crash)
        try:
            return _run(j, offline_transport, evaluator, m, train, gate, s0, protected, engine, templates)
        finally:
            j.db.close()


def _run(j, transport, evaluator, m, train, gate, parent, protected, engine, templates):
    best, pool, clause_lineage = 0, '' if m['arm'] == 'A0' else [], {}
    results = []
    if m.get('hint_mode', 'generic') != 'generic' or os.environ.get('TF_MECH_HINT', '0') not in ('0', ''):
        raise StopRun('Stage 5 binds Generic hint explicitly; no mechanism buckets')
    scope = {}

    def llm(system, user, *, max_tokens, temperature, stage):
        role = stage.removeprefix('tf_')
        if ROLE[role] != (max_tokens, temperature):
            raise StopRun('old role cap or temperature changed')
        return get_text(request(j, transport, m, scope['rnd'], role, scope['qid'], parent.sha256, system, user))

    # Legacy distill/merge catch Exception; make runner stop errors non-swallowable at that port.
    class AbortLegacy(BaseException):
        pass

    def legacy_llm(*a, **kw):
        try:
            return llm(*a, **kw)
        except RemoteFailure:
            raise
        except Exception as e:
            raise AbortLegacy() from e

    old = legacy_functions(engine, templates, legacy_llm)
    for rnd, qids in enumerate(m['round_qids'], 1):
        stored = j.db.execute('SELECT value FROM rounds WHERE round=?', (rnd,)).fetchone()
        if stored:
            row = json.loads(stored[0])
            if row['parent_sha256'] != parent.sha256:
                raise StopRun('broken committed parent chain')
            check_skill_hash(skill_from(row['skill']), row['committed_sha256'], 'resumed parent')
        else:
            distilled, evidence = [], []
            for qid in qids:
                scope.update(rnd=rnd, qid=qid)
                it = train[qid]
                p = solve(j, transport, evaluator, m, rnd, 'parent', it, parent.render(), parent.sha256)
                candidates = []
                for slot in range(4):
                    hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
                    pool_text = pool if m['arm'] == 'A0' else canonical([x for x in pool if x['disposition'] == 'retained'])
                    user = old['make_rewriter_user'](parent.render(), it['question'], it['test_repr'], pool_text, hint)
                    res = request(j, transport, m, rnd, 'rewrite', qid, parent.sha256, old['REWRITER_SYSTEM'], user, slot)
                    candidate = old['clean_skill_text'](res['content'], parent.render()) if (
                        isinstance(res.get('content'), str) and not res.get('infra')) else parent.render()
                    candidates.append(candidate)
                if not any(c.strip() != parent.render().strip() for c in candidates):
                    raise StopRun('all four variants degenerated')
                variants = []
                for slot, candidate in enumerate(candidates):
                    v = solve(j, transport, evaluator, m, rnd, 'train', it, candidate, parent.sha256, slot)
                    variants.append({'slot': slot, 'skill': candidate, 'hard': v['hard'], 'pass': v['soft'],
                                     'delta': v['soft'] - it['s0_soft'], 'real': candidate.strip() != parent.render().strip(),
                                     'test_fail_reason': v['reason']})
                j.artifact(f'{rnd}/behavior/{qid}', {'parent': {k: p[k] for k in ('hard','soft','reason')},
                           'variants': [{k: v[k] for k in ('slot','hard','pass','real','test_fail_reason')} for v in variants]})
                if m['arm'] == 'A0':
                    exp = old['distill_experiences'](it['question'], variants, num_exp=3, v2=False)
                    distilled.append(exp)
                    j.artifact(f'{rnd}/distill/{qid}', {'legacy_text': exp})
                else:
                    def stage(role, prompt):
                        system = m.get('a1_system', {}).get(role, 'APPS-Plus evidence extractor')
                        return request(j, transport, m, rnd, role, qid, parent.sha256, system, prompt)
                    es, err = a1_distill(m, rnd, qid, p, variants, stage)
                    evidence.extend(es)
                    j.artifact(f'{rnd}/distill/{qid}', {'occurrences': [asdict(e) | {'id': e.evidence_id} for e in es], 'error': err})
            scope.update(rnd=rnd, qid='-')
            patch_error = None
            proposed_lineage = dict(clause_lineage)
            if m['arm'] == 'A0':
                next_pool = old['merge_experiences'](distilled, pool, max_exp=12, v2=False)
                candidate = parse_skill(old['compose_global_skill'](parent.render(), next_pool, v2=False))
                ops = []
            else:
                def stage(role, prompt):
                    system = m.get('a1_system', {}).get(role, 'APPS-Plus knowledge curator')
                    return request(j, transport, m, rnd, role, '-', parent.sha256, system, prompt)
                decisions, merge_error = a1_merge(tuple(evidence), pool, stage)
                next_pool = [asdict(d) for d in decisions.values()]
                j.artifact(f'{rnd}/merge', {'decisions': next_pool, 'error': merge_error})
                try:
                    # Send the concrete records, including retained evidence from prior rounds.
                    records = {}
                    for (value,) in j.db.execute('SELECT value FROM artifacts'):
                        for e in json.loads(value).get('occurrences', []):
                            records[e['id']] = e
                    if any(d.evidence_id not in records for d in decisions.values() if d.disposition == 'retained'):
                        raise StopRun('missing retained evidence blob')
                    prompt = canonical({'task': 'Return JSON {parent_sha256, operations}. Only add/modify/delete/merge. '
                                      'Each operation must have action,sources,before_hashes,outputs,evidence_ids,reason,after_id. '
                                      'outputs are objects {clause_id,text}; if no safe edit return empty operations.',
                                      'parent_sha256': parent.sha256, 'protected': sorted(protected),
                                      'clauses': [asdict(c) | {'sha256': digest(c.text)} for c in parent.clauses],
                                      'retained': [asdict(d) | {'evidence': records[d.evidence_id]}
                                                   for d in decisions.values() if d.disposition == 'retained']})
                    candidate, ops = accepted_patch(parent, get_text(stage('compose', prompt)), decisions, protected)
                    if merge_error is not None:
                        raise ValueError('cannot submit after invalid merge')
                    for op in ops:
                        support = {eid for source in op.sources for eid in proposed_lineage.pop(source, [])}
                        support.update(op.evidence_ids)
                        for clause in op.outputs:
                            proposed_lineage[clause.clause_id] = sorted(support)
                except (RemoteFailure, TypeError, ValueError, KeyError, AttributeError) as e:
                    patch_error, candidate, ops = type(e).__name__, parent, []
            scores = {}
            if candidate.sha256 != parent.sha256:
                for qid, it in gate.items():
                    scores[qid] = solve(j, transport, evaluator, m, rnd, 'gate', it, candidate.render(), parent.sha256)['hard']
            rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
            regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
            uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
            net = rescue - regress - uncertain
            accepted = bool(scores) and (net > best or (net == best and len(candidate.render()) < len(parent.render())))
            committed = candidate if accepted else parent
            row = {'round': rnd, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
                   'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
                   'applied_patch': [asdict(p) for p in ops] if accepted else [], 'patch_error': patch_error,
                   'accepted': accepted, 'pool': next_pool, 'best': net if accepted else best,
                   'lineage': proposed_lineage if accepted else clause_lineage, 'gate': scores,
                   'true_regressions': regress, 'rescues': rescue, 'candidate_infra': sum(v is None for v in scores.values()),
                   'spent': j.spent}
            j.commit(rnd, row)
        parent = skill_from(row['skill'])
        if parent.sha256 != row['committed_sha256'] or row['spent'] > j.spent:
            raise StopRun('invalid committed snapshot')
        pool, best, clause_lineage = row['pool'], row['best'], row['lineage']
        results.append(row)
    return results


def bundle_scores(j, m, transport, evaluator, full_round, s0_text, gate_items):
    """One post-freeze bundle ablation on historical Val; never feeds the gate.

    With only accepted knowledge edits in A1, reverting *all* edits gives S0.
    The fresh ablated score is distinguished from the historical S0 reference.
    """
    if (m.get('mode') != 'offline-fixture' or m.get('paid_authorized') is not False or
            m.get('route') != 'fixture://glm' or m.get('arm') != 'A1'):
        raise StopRun('bundle scoring offline/A1 only')
    if full_round['committed_sha256'] == parse_skill(s0_text).sha256:
        return {'status': 'no_committed_change'}
    items = {str(i['id']): i for i in gate_items}
    if len(items) != len(gate_items) or not items:
        raise StopRun('invalid frozen historical Val IDs')
    full = skill_from(full_round['skill'])
    if full.sha256 != full_round['committed_sha256']:
        raise StopRun('committed bytes changed')
    scores = {role: {qid: solve(j, transport, evaluator, m, 0, role, i, text, full.sha256)['hard']
                     for qid, i in items.items()} for role, text in (('audit', full.render()), ('ablation', s0_text))}
    common = sorted(q for q in items if None not in (scores['audit'][q], scores['ablation'][q]))
    return {'status': 'historical_val_descriptive', 'common_ids': common, 'role_scores': scores,
            'uniq_rescue': [q for q in common if (items[q]['s0_hard'], scores['ablation'][q], scores['audit'][q]) == (0,0,1)],
            'true_regression': [q for q in common if (items[q]['s0_hard'], scores['ablation'][q], scores['audit'][q]) == (1,1,0)],
            'net': sum(scores['audit'][q] - scores['ablation'][q] for q in common)}


def compare_frozen_val(directory, db_path, manifest, *, offline_transport, evaluator, crash=lambda *_: None):
    """Read committed rows under the same lock; re-score full/ablation on Gate IDs only."""
    if (manifest.get('mode') != 'offline-fixture' or manifest.get('paid_authorized') is not False or
            manifest.get('route') != 'fixture://glm' or manifest.get('arm') != 'A1'):
        raise StopRun('frozen comparison offline/A1 only')
    inputs = read_inputs(directory, manifest)
    db_path = Path(db_path).absolute()
    if (db_path.parent.resolve() != db_path.parent or db_path.is_symlink() or not db_path.is_file() or
            any(x.lower() in {'test','tests'} for x in db_path.parts)):
        raise StopRun('unsafe frozen checkpoint location')
    with locked(db_path):
        j = Journal(db_path, manifest, crash)
        try:
            rows = [json.loads(v) for (v,) in j.db.execute('SELECT value FROM rounds ORDER BY round')]
            if len(rows) != 2 or rows[0]['parent_sha256'] != parse_skill(inputs['s0.md']).sha256 or (
                    rows[0]['committed_sha256'] != rows[1]['parent_sha256']):
                raise StopRun('both rounds must be committed before historical Val comparison')
            return bundle_scores(j, manifest, offline_transport, evaluator, rows[-1], inputs['s0.md'], inputs['gate.json'])
        finally:
            j.db.close()
