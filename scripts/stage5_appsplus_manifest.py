"""Build an offline provenance snapshot from an explicit allowlist (no Test access)."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / 'data/appsplus_seed42_boltonsplit'
RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
S0 = ROOT.parent / 'skillopt/skillopt/envs/appsplus/skills/initial.md'
SKILLOPT = ROOT / 'outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md'


def digest(b):
    return sha256(b).hexdigest()


def as_bytes(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()


def record(path, ids=None):
    result = {'path': str(path.relative_to(ROOT.parent)), 'sha256': digest(path.read_bytes())}
    if ids is not None:
        result.update({'n': len(ids), 'sorted_ids': sorted(ids), 'sorted_ids_sha256': digest(as_bytes(sorted(ids)))})
    return result


def normalized_question(q):
    return ' '.join(unicodedata.normalize('NFKC', q).casefold().split())


def main():
    train_path, val_path = (SPLIT / split / 'items.json' for split in ('train', 'val'))
    train, val = ([*json.loads(path.read_bytes())] for path in (train_path, val_path))
    ti, vi = ([str(x['id']) for x in rows] for rows in (train, val))
    if len(set(ti)) != len(ti) or len(set(vi)) != len(vi) or set(ti) & set(vi):
        raise ValueError('invalid train/val identity')
    train_questions = {normalized_question(x['question']) for x in train}
    overlap_ids = [str(x['id']) for x in val if normalized_question(x['question']) in train_questions]
    cache_path = RUN / 's0_cache_val_d5.json'
    cache = json.loads(cache_path.read_bytes())
    if set(vi) != set(cache):
        raise ValueError('historical Val D5 cache does not match split')
    legal, excluded, distribution = [], [], Counter()
    for x in val:
        qid = str(x['id'])
        row = cache[qid]
        pr = row.get('pass_rate')
        status = 'infra' if row.get('agent_ok') is not True or not isinstance(pr, (int, float)) or pr < 0 else ('pass' if pr >= 1 else 'fail')
        (excluded if status == 'infra' else legal).append(qid)
        distribution[f'{x["difficulty"]}/{status}'] += 1
    final = RUN / 'tf_global_skill.md'
    log = RUN.parent.with_suffix('.launch.log')
    train_s0_path = ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'
    train_s0 = json.loads(train_s0_path.read_bytes())
    log_lines = list(enumerate(log.read_text().splitlines(), 1))
    rounds = []
    observed_train_ids = set()
    round_no = 0
    forward = {}
    for line_no, line in log_lines:
        if match := re.match(r'Iter (\d)/3', line):
            round_no = int(match[1])
        if match := re.search(r'\[(\d+)/70\] (\d+)\s+\w+: best_delta=[+\-\d.]+ \(deltas=(\[[^\]]+\])', line):
            idx, qid, delta = match.groups()
            if not round_no or qid not in set(ti) or qid in observed_train_ids:
                raise ValueError('unexpected historical training identity')
            observed_train_ids.add(qid)
            baseline = train_s0[qid]
            deltas = json.loads(delta)
            reason = baseline.get('fail_reason') or ''
            forward.setdefault(round_no, []).append({'order': int(idx), 'qid': qid, 'log_line': line_no,
                'rounded_deltas': deltas, 's0_pass_rate': baseline['pass_rate'],
                's0_fail_reason_kind': reason.split(':', 1)[0] if reason else None,
                's0_fail_reason_sha256': digest(reason.encode()) if reason else None,
                's0_fail_reason_ref': f'/{qid}/fail_reason', 'raw_response': None,
                'item_distill_output': None,
                'compatible_with_full_pass_after_rounding': abs(baseline['pass_rate'] + max(deltas) - 1) <= 0.0051})
    if any(len(forward.get(i, [])) != 70 for i in (1, 2, 3)):
        raise ValueError('incomplete history extraction')
    for rnd in range(1, 4):
        skill, pool, val_log = [RUN / t.format(rnd) for t in ['skill_iter{}.md', 'experience_iter{}.md', 'net_val_iter{}.jsonl']]
        rows = [json.loads(line) for line in val_log.read_text().splitlines()]
        if len(rows) != len(vi) or {str(r['id']) for r in rows} != set(vi):
            raise ValueError('historical candidate row IDs do not match Val')
        lines = pool.read_text().splitlines()
        occurrences = [{'occurrence_id': f'glm-012501:r{rnd}:G{m[1]}', 'tag': f'G{m[1]}', 'line': i, 'heading': line.strip()}
                       for i, line in enumerate(lines, 1) if (m := re.search(r'\[G(\d+)\]', line)) and line.strip().startswith('[G')]
        rounds.append({'round': rnd, 'pool': record(pool), 'candidate_skill': record(skill),
                       'val_rows': record(val_log), 'events': dict(Counter(r['event'] for r in rows)),
                       'ordered_train_qids_sha256': digest(as_bytes([x['qid'] for x in forward[rnd]])),
                       'historical_forward_records': forward[rnd], 'pool_occurrences': occurrences})
    payload = {'schema': 'stage5-offline-snapshot-v1', 'paid_authorized': False,
               'split_source': record(SPLIT / 'split_manifest.json'),
               'train_source': record(train_path, ti), 'val_source': record(val_path, vi),
               'train_val_normalized_exact_prompt_overlap_val_ids': overlap_ids,
               's0_source_file': record(S0), 'historical_committed_skill': record(final),
               'true_skillopt_reference_file': record(SKILLOPT),
               'historical_launch_log': record(log), 'historical_s0_train_cache': record(train_s0_path),
               'historical_s0_val_cache': record(cache_path),
               'historical_val_gate_eligible': {'n': len(legal), 'sorted_ids': sorted(legal),
                                                'sorted_ids_sha256': digest(as_bytes(sorted(legal)))},
               'historical_val_excluded_ids': sorted(excluded), 'val_difficulty_by_s0_status': dict(distribution),
               'independent_audit_ids': None, 'future_train_order_ids': None, 'rounds': rounds}
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
