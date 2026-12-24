"""Post-run analysis for the formal A0/A1 experiment (0 API).

Unified definition set (both arms use the same field names):
  current_fail_to_candidate_pass   : items whose parent FAILED currently and >=1 real g=4
                                     candidate passed (rescue slots only on current_fail)
  current_pass_to_candidate_pass   : items whose parent PASSED currently; candidate pass here
                                     is NOT a rescue and never anchors A1 knowledge
  candidate_rescue_slots_current_fail : number of rescue slots (0..4) on current_fail items
  gate_executed / gate_size / net_measured : gate is only run when a candidate Skill with
                                     sha != parent exists. net is None if gate not executed.
"""
import json
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_formal_20261217'


def _round_summary(rd):
    it = rd.get('items', [])
    states = Counter(i['parent_state'] for i in it)
    cf = [i for i in it if i['parent_state'] == 'current_fail']
    cp = [i for i in it if i['parent_state'] == 'current_pass']
    cand_pass_cf = sum(1 for i in cf if i.get('candidate_rescues'))
    cand_pass_cp = sum(1 for i in cp if i.get('candidate_rescues'))
    gate = rd.get('gate') or {}
    gate_exec = len(gate) > 0
    return {
        'round': rd['round'],
        'parent_state_counts': dict(states),
        'current_fail_to_candidate_pass': cand_pass_cf,
        'current_pass_to_candidate_pass': cand_pass_cp,
        'candidate_rescue_slots_current_fail': sum(len(i.get('candidate_rescues', [])) for i in cf),
        'accepted': rd['accepted'],
        'gate_executed': gate_exec,
        'gate_size': len(gate),
        'net_measured': rd['best'] if gate_exec else None,
        'rescue_measured': rd['rescues'] if gate_exec else None,
        'regress_measured': rd['true_regressions'] if gate_exec else None,
        'candidate_infra': rd.get('candidate_infra') if gate_exec else None,
        'merge_error': rd.get('merge_error'),
        'patch_error': rd.get('patch_error'),
        'applied_patch_ops': len(rd.get('applied_patch') or []),
        'candidate_sha256': rd['candidate_sha256'],
        'parent_sha256': rd['parent_sha256'],
        'committed_sha256': rd['committed_sha256'],
        'candidate_differs_from_parent': rd['candidate_sha256'] != rd['parent_sha256'],
        'n_validated_evidence': rd.get('n_validated_evidence'),
        'retained_after_merge': sum(1 for p in rd.get('pool', []) if isinstance(p, dict) and p.get('disposition') == 'retained')
                              if isinstance(rd.get('pool'), list) else None,
        'call_spent': rd.get('spent'),
    }


def arm_summary(arm):
    db = OUT / arm / 'journal.sqlite'
    d = sqlite3.connect(db)
    calls = d.execute('select status, count(*) from calls group by status').fetchall()
    role_round = Counter()
    for (cid,) in d.execute('select id from calls'):
        parts = cid.split('/')
        if len(parts) >= 3:
            role_round[(parts[1], parts[2])] += 1
    tin = tout = 0
    finish = Counter()
    for (r,) in d.execute('select response from calls where response is not null'):
        j = json.loads(r)
        u = j.get('usage') or {}
        tin += u.get('prompt_tokens', 0)
        tout += u.get('completion_tokens', 0)
        finish[j.get('finish_reason')] += 1
    rounds = [json.loads(v) for (v,) in d.execute('select value from rounds order by round')]
    per_round = [_round_summary(rd) for rd in rounds]
    row = {'arm': arm, 'calls_by_status': dict(calls), 'in_tokens': tin, 'out_tokens': tout,
           'finish_reason_counts': dict(finish), 'call_roles_by_round': {f'{r}/{role}': n for (r, role), n in sorted(role_round.items())},
           'rounds': per_round, 'raw_rounds': rounds}
    # mark A1 truncation status
    if arm == 'A1':
        for pr in per_round:
            pr['status'] = ('candidate_build_failed_merge_truncated'
                            if pr['merge_error'] and not pr['candidate_differs_from_parent'] else 'normal')
            pr['net_note'] = 'not measured; gate skipped because candidate == parent' if not pr['gate_executed'] else None
    d.close()
    return row


def main():
    res = {}
    for arm in ('A0', 'A1'):
        if (OUT / arm / 'journal.sqlite').exists():
            res[arm] = arm_summary(arm)
    out = OUT / 'analysis.json'
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for arm, r in res.items():
        print(f"== {arm} calls={r['calls_by_status']} in={r['in_tokens']} out={r['out_tokens']} finish={r['finish_reason_counts']}")
        for rd in r['rounds']:
            print(f"   round {rd['round']}: states={rd['parent_state_counts']} "
                  f"cf->cand_pass={rd['current_fail_to_candidate_pass']} cp->cand_pass={rd['current_pass_to_candidate_pass']} "
                  f"rescue_slots_cf={rd['candidate_rescue_slots_current_fail']} "
                  f"gate_exec={rd['gate_executed']} gate_size={rd['gate_size']} net_measured={rd['net_measured']} "
                  f"accepted={rd['accepted']} merge_err={rd['merge_error']} patch_err={rd['patch_error']} "
                  f"cand!=parent={rd['candidate_differs_from_parent']} committed={rd['committed_sha256'][:12]}")
        print('   roles:', r['call_roles_by_round'])
    print('\nanalysis written to', out)


if __name__ == '__main__':
    main()
