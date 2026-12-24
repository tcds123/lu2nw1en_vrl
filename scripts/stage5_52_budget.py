"""Stage 5.2 budget recalculation from real historical usage + local tokenizer (0 API).

Sources (all explicit, no Test):
  * historical GLM S0 usage: outputs/rq3/glm-5.2-s0-thinkingoff_20261206/
      calls_s0.jsonl (785 Train) and calls_val_s0.jsonl (394 Val) — prompt/completion tokens
  * frozen S0 skill, Train items, historical Val 337 eligible items (manifest-pinned)
  * local Qwen3 tokenizer as a *proxy* tokenizer (no GLM tokenizer is available locally;
    proxy counts are labelled as estimates, never as GLM bills)
  * role caps/temps from stage5_run.ROLE; plan: 2 rounds x 70 Train qids, g=4, G=337 gate

Outputs docs/stage5_appsplus_stage52_20261216/budget_recalc.json with:
  * per-round, per-arm logical call counts (base), solver retry upper bound (if allowed),
  * token estimates: input (proxy tokenizer) + output cap upper bound, per role and total,
  * cost *formula* only (no unit price is assumed; a parameterized sheet lets an approved
    price table be plugged in without changing counts).
"""
import json
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import stage5_run as R  # noqa: E402

OUT = REPO / 'docs/stage5_appsplus_stage52_20261216'
S0_DIR = REPO / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206'
VAL = REPO / 'data/appsplus_seed42_boltonsplit/val/items.json'
TRAIN = REPO / 'data/appsplus_seed42_boltonsplit/train/items.json'
MANIFEST = REPO / 'docs/stage5_appsplus_manifest_20261216.json'
TOK = REPO / 'models/Qwen3-4B-Instruct-2507'


def load_calls(name):
    return [json.loads(l) for l in (S0_DIR / name).read_text().splitlines() if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calls_train = load_calls('calls_s0.jsonl')
    calls_val = load_calls('calls_val_s0.jsonl')
    mf = json.loads(MANIFEST.read_text())
    elig = set(mf['historical_val_gate_eligible']['sorted_ids'])
    val_items = [x for x in json.loads(VAL.read_text()) if str(x['id']) in elig]
    train_items = json.loads(TRAIN.read_text())

    # 1. historical S0 usage (observed, real GLM bills for S0 solver role)
    def stats(rows):
        pt = [r['prompt_tokens'] for r in rows]
        ct = [r['completion_tokens'] for r in rows]
        return {'n': len(rows), 'prompt_tokens': {'mean': round(st.mean(pt), 1), 'median': st.median(pt),
                                                  'max': max(pt)},
                'completion_tokens': {'mean': round(st.mean(ct), 1), 'median': st.median(ct),
                                      'max': max(ct), 'p95': sorted(ct)[int(0.95 * len(ct))]},
                'finish_length': sum(1 for r in rows if r['finish_reason'] == 'length'),
                'failed_hard0': sum(1 for r in rows if r.get('hard') == 0),
                'agent_ok': sum(1 for r in rows if r.get('agent_ok'))}
    hist = {'calls_s0_train': stats(calls_train), 'calls_val_s0': stats(calls_val)}
    # fail pool (agent_ok and hard==0) from train cache
    train_cache = json.loads((REPO / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json').read_text())
    fail_pool = [q for q, v in train_cache.items() if v.get('agent_ok') is True and v.get('hard') == 0]
    hist['train_fail_pool'] = len(fail_pool)

    # 2. proxy tokenizer measurements for request inputs (per role prompt skeleton)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK), use_fast=True)
    def ntok(s):
        return len(tok.encode(s, add_special_tokens=False))
    # solver user text for train and val items (the dominant input for train/parent/gate roles)
    train_user = [ntok(x['question']) for x in train_items]
    val_user = [ntok(x['question']) for x in val_items]
    # historical prompt tokens vs proxy: calibrate ratio on the historical S0 calls if possible
    # (S0 prompt = system+skill+user; we don't store the exact prompt text here, so report proxy only)
    proxy = {'train_question_tokens': {'mean': round(st.mean(train_user), 1), 'p95': sorted(train_user)[int(0.95*len(train_user))], 'max': max(train_user)},
             'val_question_tokens': {'mean': round(st.mean(val_user), 1), 'p95': sorted(val_user)[int(0.95*len(val_user))], 'max': max(val_user)}}
    # system prompt size proxy: solver template + S0 skill
    s0 = (Path('/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md')).read_text()
    import stage5_appsplus_prod as P
    sysmsg = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=f'## Skill\n{s0.strip()}\n\n')
    proxy['solver_system_tokens_with_s0'] = ntok(sysmsg)
    proxy['solver_system_tokens_s0_plus_growth_2x'] = ntok(sysmsg) * 2
    proxy['rewriter_prompt_skeleton_tokens'] = ntok(s0) + 800  # rules + task field + hint

    # 3. logical call counts for the Stage 5.2 plan (2 rounds, 70 train qids/round, g=4, G=337)
    T = 70
    G = len(val_items)
    R2 = 2
    per_arm_round = {
        'rewrite': 4 * T,
        'train_solver': 4 * T,
        'parent_diag': T,
        'distill': T,
        'merge': 1,
        'compose': 1,
        'gate': G,
    }
    per_arm_round['gate_note'] = 'only when candidate != parent (patch accepted); upper bound assumes every round gates'
    calls = {}
    for key in ('rewrite', 'train_solver', 'parent_diag', 'distill', 'merge', 'compose', 'gate'):
        calls[key] = {'per_arm_round': per_arm_round[key], 'per_arm_2rounds': per_arm_round[key] * R2,
                      'both_arms_2rounds': per_arm_round[key] * R2 * 2}
    total_base = {k: calls[k]['both_arms_2rounds'] for k in ('rewrite', 'train_solver', 'parent_diag', 'distill', 'merge', 'compose', 'gate')}
    calls['total_both_arms_2rounds'] = sum(total_base.values())
    calls['total_per_arm_2rounds'] = sum(v for k, v in total_base.items()) // 2

    # ablation on historical Val: A1 final full + reversed bundle + (S0 ref) - uses audit/ablation roles
    # 337*2 = 674 calls if both arms' commit; but Stage 5.2 says minimal: 1 bundle ablation on Val
    calls['ablation_val_bundle'] = {'full': G, 'ablated': G, 'total': 2 * G}

    # 4. token upper bounds (cap-based, deterministic) and proxy estimates (input)
    caps = {k: v[0] for k, v in R.ROLE.items()}
    # role -> instance count per arm 2 rounds
    role_instances = {
        'rewrite': 8 * T,        # 4*2*70 per arm
        'train': 8 * T,          # solver on train variants
        'parent': 2 * T,
        'distill': 2 * T,
        'merge': 2,
        'compose': 2,
        'gate': 2 * G,
    }
    tok_budget = {}
    total_out_cap = 0
    for role, n in role_instances.items():
        out_cap = n * caps[role]
        total_out_cap += out_cap * 2  # both arms
        tok_budget[role] = {'calls_per_arm_2rounds': n, 'output_cap_per_call': caps[role],
                            'output_cap_tokens_per_arm': out_cap, 'output_cap_tokens_both_arms': out_cap * 2}
    tok_budget['ablation_2x337'] = {'calls': 2 * G, 'output_cap_per_call': caps['ablation'],
                                    'output_cap_tokens': 2 * G * caps['ablation']}
    tok_budget['total_output_cap_both_arms'] = total_out_cap + 2 * G * caps['ablation']

    # proxy input token estimate (per role) using measured question tokens + system sizes
    sys_t = proxy['solver_system_tokens_with_s0']
    in_est = {
        'rewrite': (8 * T) * (proxy['rewriter_prompt_skeleton_tokens'] + proxy['train_question_tokens']['mean']),
        'train': (8 * T) * (sys_t + proxy['train_question_tokens']['mean']),
        'parent': (2 * T) * (sys_t + proxy['train_question_tokens']['mean']),
        'distill': (2 * T) * (proxy['rewriter_prompt_skeleton_tokens'] + 2000),
        'merge': 2 * 4000,
        'compose': 2 * 6000,
        'gate': (2 * G) * (sys_t + proxy['val_question_tokens']['mean']),
    }
    in_est_both = {k: v * 2 for k, v in in_est.items()}
    in_est_total = sum(in_est_both.values()) + 2 * G * (sys_t + proxy['val_question_tokens']['mean'])

    # 5. retry upper bound
    retry = {}
    # solver retries allowed at most once per logical solver call (train + parent + gate + ablation)
    solver_calls_both = role_instances['train'] * 2 + role_instances['parent'] * 2 + role_instances['gate'] * 2 + 2 * G
    retry = {'max_attempts_base': calls['total_both_arms_2rounds'] + 2 * G,
             'max_attempts_with_one_solver_retry': calls['total_both_arms_2rounds'] + 2 * G + solver_calls_both,
             'solver_calls_both_arms': solver_calls_both,
             'token_retry_extra_cap': solver_calls_both * caps['train'],
             'note': 'runner revision has no automatic retry; upper bound assumes a future approved one-retry policy'}

    # 6. money: no unit price is assumed (per prereg); give formula + per-million-price table
    cost_formula = {'formula': 'cost = in_tokens * price_in_per_M / 1e6 + out_tokens * price_out_per_M / 1e6',
                    'in_tokens_proxy_estimate_both_arms': round(in_est_total),
                    'out_tokens_cap_upper_both_arms': tok_budget['total_output_cap_both_arms'],
                    'price_table_needed': 'approved GLM-5.2 unit price per 1M in/out tokens (not in repo); '
                                          'multiply the two token counts by it. No price is invented here.',
                    'sensitivity_examples_per_1M_out': {}}
    for price in (1, 2, 5, 10):
        cost_formula['sensitivity_examples_per_1M_out'][f'out_price_{price}'] = round(
            tok_budget['total_output_cap_both_arms'] * price / 1e6, 2)
    # historical actual S0 spend reference
    hist_spend = {'train_s0_tokens': sum(r['prompt_tokens'] + r['completion_tokens'] for r in calls_train),
                  'val_s0_tokens': sum(r['prompt_tokens'] + r['completion_tokens'] for r in calls_val)}
    out = {
        'schema': 'stage5-appsplus-budget-v52',
        'frozen_at': '2026-12-16',
        'paid_authorized': False,
        'plan': {'rounds': R2, 'train_n_per_round': T, 'g': 4, 'gate_G': G, 'arms': ['A0', 'A1'],
                 'solver_cap': caps['train'], 'test_access': 'none'},
        'historical_usage': hist,
        'proxy_tokenizer': {'name': 'Qwen2TokenizerFast (Qwen3-4B-Instruct-2507) as proxy; NOT GLM tokenizer',
                            **proxy},
        'logical_calls': calls,
        'token_budget_by_role': tok_budget,
        'input_tokens_proxy_estimate_both_arms': {k: round(v) for k, v in in_est_both.items()},
        'input_tokens_proxy_total_both_arms': round(in_est_total),
        'retry_upper_bound': retry,
        'cost': cost_formula,
        'historical_s0_actual_tokens': hist_spend,
    }
    (OUT / 'budget_recalc.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ('logical_calls', 'retry_upper_bound', 'cost')}, indent=1, ensure_ascii=False))
    print('hist', json.dumps(hist, indent=1, ensure_ascii=False)[:1200])


if __name__ == '__main__':
    main()
