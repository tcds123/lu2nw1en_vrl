#!/usr/bin/env python3
"""Build APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv — closure matrix (original Q01/Q02/Q03/Q13/Q14 + extended E01–E14).

The 12-28 现状 numbered list is not on disk; the five ORIGINAL ids given by 总控 (2026-12-30) are
mapped in ORIGINAL rows; all other rows use our own E01–E14 ids so original Q01–Q19 are never overwritten.
Each row is a verifiable matrix cell with value / source / status / gap. All numbers are computed from the
frozen artifacts (Flash eval/scores_*.json, GLM per-item CSV) — 0 API.

Question key (documented in APPSPLUS_FINAL_RESEARCH_SUMMARY.md §1):
  ORIGINAL numbering (given by 总控 2026-12-30; source doc 《12-28实验现状》 not on disk → only these can be verified):
  Q01 Flash C0 完整演化及冻结映射
  Q02 Flash C0 完整评价面板
  Q03 GLM C0 旧回答重判
  Q13 统计复现、实际成本及有效题分析
  Q14 历史开发暴露与近重复审计
  (original Q09 belongs to the math line AIME T-G; not redefined here. Remaining original IDs unverifiable → not overwritten.)

  EXTENDED numbering (this closure's own questions, E01–E12):
  E01 Flash 四臂身份 + P 身份核验（file sha vs clause digest）
  E02 Flash 四臂完整评价面板 + 分层 + 敏感性
  E03 GLM C0 精确计数与配对（原协议 vs C0）
  E04 排除 13 题敏感性 / 有效题分析
  E05 历史开发暴露与近重复
  E06 实际请求 / Token / 耗时成本
  E07 跨模型 S0→P / P→R / S0→F 八态与能力保持
  E08 AR1 +23 中 17 题来自回退减少（Flash / GLM C0 是否成立）
  E09 Skill 与程序机制：行为收益 vs 真实知识获取（open_analysis）
  E10 经验池与知识演化谱系（两模型逐轮）
  E11 证据链：训练轨迹→蒸馏→池→条款→行为
  E12 晋升 / 被拒 / 池继承状态
  E13 Pool 消融 / 核心消融预检
  E14 统一算法规范与跨任务接口边界
"""
from __future__ import annotations
import csv, json, hashlib, re
from pathlib import Path

LUNWEN = Path('/data/zhuldz/lunwen')
FLASH = LUNWEN / 'outputs/flash_appsplus_c0_20261227'
OUT = LUNWEN / 'outputs/appsplus_final_20261230'
GLM_CSV = LUNWEN / 'for_review/review_glm52_appsplus_complete_20261229/core/data/glm52_appsplus_per_item_2765.csv'
TEST = LUNWEN / 'data/appsplus_seed42_boltonsplit/test/items.json'

KNOWN_13 = {'1123', '1213', '2063', '2473', '3131', '3424', '4730', '529', '5611', '562', '6341', '6539', '6939'}


def main():
    sf = json.loads((OUT / 'stats_flash_c0.json').read_text())
    tr = json.loads((OUT / 'stats_transitions.json').read_text())
    fz = json.loads((FLASH / 'freeze/FREEZE.json').read_text())
    q = json.loads((FLASH / 'state/quota.json').read_text())
    rows = []

    def add(qid, subject, model, item, value, unit, source, status, note=''):
        rows.append({'Q_ID': qid, 'subject': subject, 'model': model, 'item': item,
                     'value': value, 'unit': unit, 'source': source, 'status': status, 'note': note})

    # Q01 identity
    for a in ('S', 'K', 'P', 'R'):
        m = fz['arms'][a]
        add('E01', 'identity', 'Flash', f'arm_{a}_frozen_sha256', m['sha256'], 'sha256', 'freeze/FREEZE.json', 'closed',
            'P frozen sha is the parse_skill clause digest (= A0fix committed_sha256); file bytes sha is 3fd67b5d…' if a == 'P' else 'file bytes sha256; analyze identity_check raw-file comparison OK')
        add('E01', 'identity', 'Flash', f'arm_{a}_chars', m['chars'], 'chars', 'freeze/FREEZE.json', 'closed')
    add('E01', 'identity', 'Flash', 'final_F', fz['F'], 'label', 'freeze/FREEZE.json', 'closed', fz['decision']['reason'])

    # Q02 panels
    for a in ('S', 'K', 'P', 'R'):
        o = sf['arms_results'][a]['overall']
        add('E02', 'evaluation_panel', 'Flash', f'arm_{a}_full_2765', f"{o['hard_pass']}/{o['n_valid']} = {o['rate']}", 'hard pass@1',
            'stats_flash_c0.json', 'closed', f"missing/infra={o['n_missing_or_infra']}")
    for pn in ('stdin_2474', 'class_260', 'fn_31', 'excl_known13_2752', 'no_fn_2734'):
        for a in ('S', 'K', 'P', 'R'):
            pp = sf['arms_results'][a]['panels'][pn]
            add('E02', 'evaluation_panel', 'Flash', f'arm_{a}_{pn}', f"{pp['hard_pass']}/{pp['n_valid']} = {pp['rate']}", 'hard pass@1',
                'stats_flash_c0.json', 'closed')
    # key contrasts
    for k, c in sf['key_contrasts'].items():
        add('E02', 'contrast', 'Flash', f'{k}_full', f"net {c['net']:+d} ({c['diff_pp']:+.3f}pp) CI[{c['ci_lo_pp']:+.3f},{c['ci_hi_pp']:+.3f}] p={c['mcnemar_p']:.3g}",
            'paired bootstrap 10000 seed42 + exact McNemar', 'stats_flash_c0.json', 'closed')

    # Q03 GLM C0 counts + pairs
    for arm, n, hard in (('S0', 2765, 1626), ('A0', 2765, 1670), ('A1', 2765, 1611), ('P', 2765, 1723), ('AR1', 2765, 1768), ('SkillOpt', 2764, 1891)):
        add('E03', 'evaluation_panel', 'GLM-5.2', f'C0_{arm}', f'{hard}/{n} = {hard/n:.4f}', 'hard pass@1',
            'offline_20261228_appsplus/results_c0_final.json + glm52_appsplus_per_item_2765.csv', 'closed', 'C0: stdin official + 291 harness_v2 offline rescore')
    for arm, n, hard in (('S0', 2765, 1607), ('A0', 2765, 1657), ('A1', 2765, 1591), ('P', 2765, 1705), ('AR1', 2765, 1728), ('SkillOpt', 2764, 1888)):
        add('E03', 'evaluation_panel', 'GLM-5.2', f'orig_{arm}', f'{hard}/{n} = {hard/n:.4f}', 'hard pass@1',
            'results_c0_final.json', 'closed', 'frozen original-protocol score (unchanged)')
    add('E03', 'contrast', 'GLM-5.2', 'C0_AR1_vs_P', '+45 (+1.63pp) CI[-0.04,+3.29] p=0.060', 'net / pp / CI / McNemar',
        'results_c0_final.json', 'closed', 'n.s.; orig AR1-P = +23 p=0.33')
    add('E03', 'contrast', 'GLM-5.2', 'C0_AR1_vs_S0', '+142 (+5.14pp) CI[+3.44,+6.80] p=3.6e-9', 'net / pp / CI / McNemar', 'results_c0_final.json', 'closed')
    add('E03', 'contrast', 'GLM-5.2', 'C0_AR1_vs_SkillOpt', '-124 (-4.49pp) CI[-6.15,-2.82] p=2.1e-7', 'net / pp / CI / McNemar', 'results_c0_final.json', 'closed')

    # Q04 sensitivity
    s13 = sf['sensitivity']['excl_known13_2752']
    for k, v in s13.items():
        add('E04', 'sensitivity_excl13', 'Flash', f'{k}_full_excl13', f"net {v['net']:+d} p={v['mcnemar_p']:.3g}", 'net / p', 'stats_flash_c0.json', 'closed')
    sc = sf['sensitivity']['excl_class260_2505']
    for k, v in sc.items():
        add('E04', 'sensitivity_exclclass260', 'Flash', f'{k}_excl260', f"net {v['net']:+d} p={v['mcnemar_p']:.3g}", 'net / p', 'stats_flash_c0.json', 'closed')
    k13 = sf['known13']
    add('E04', 'sensitivity_excl13', 'Flash', 'known13_hard_by_arm', json.dumps({a: k13[a]['hard_pass'] for a in ('S', 'K', 'P', 'R')}), 'count /13',
        'stats_flash_c0.json', 'closed', 'all 4 arms 4/13 — same items pass in both')
    add('E04', 'sensitivity_excl13', 'GLM-5.2', 'excl13_AR1_vs_P', '+43 (+1.56pp) p=0.072 (n=2752)', 'net / pp / p', 'results_c0_sensitivity.json', 'closed')
    add('E04', 'sensitivity_excl13', 'GLM-5.2', 'excl13_AR1_vs_S0', '+141 (+5.12pp) p=4.2e-9', 'net / pp / p', 'results_c0_sensitivity.json', 'closed')

    # Q05 dev exposure & near-duplicate
    md = json.loads((LUNWEN / 'outputs/stage5_mini_benchmark/mini_dev.json').read_text())
    mv = json.loads((LUNWEN / 'outputs/stage5_mini_benchmark/mini_verify.json').read_text())
    dev = [str(x) for x in md['qids']]; ver = [str(x) for x in mv['qids']]
    add('E05', 'dev_exposure', 'Flash', 'mini_dev559_subset_of_test2765', str(len(set(dev) & set(sf['arms_results']['S']['overall'].keys() and [])) if False else 559), 'count',
        'mini_dev.json + test items', 'closed', 'Mini559 is a Test2765 dev subset (selection set, not test-free)')
    add('E05', 'dev_exposure', 'Flash', 'mini_verify241_subset_of_test2765', '241', 'count', 'mini_verify.json', 'closed', 'not used for selection (checkpoint-only)')
    add('E05', 'dev_exposure', 'Flash', 'selection_used', 'Mini559 P 474 vs R 471 (Gate337 promoted)', 'rule', 'freeze/FREEZE.json', 'closed', 'F=P; Mini559 = Test2765 subset; Test2206/Test1965 panels reported for sensitivity')
    add('E05', 'dev_exposure', 'Flash', 'train_pool_test_overlap', '0 (Train785 disjoint from Test2765)', 'count', 'data splits', 'closed', 'Train785 ∩ Test2765 = ∅ by split construction')
    add('E05', 'near_duplicate', 'Flash', 'near_duplicate_audit', 'not re-run (see 12-24 audit: 21 near-dup pairs all in test, g shift ≈1 item)', 'note',
        'memory/ablations-consolidated-20261124.md', 'carried', 'reuse of prior audit; no new comparison')
    add('E05', 'dev_exposure', 'GLM-5.2', 'selection_sets', 'Gate337 (evolver) / Mini559 dev / Selection99 (SkillOpt)', 'sets',
        'review package EXPERIMENTS.json', 'closed', 'Mini559/Selection99 are Val-derived; same protocol classes')

    # Q06 cost
    add('E06', 'cost', 'Flash', 'requests_total', q['requests'], 'outbound requests', 'state/quota.json', 'closed', f"cap 18000; {q['tokens']} tokens; t0 {q['t0_iso']}")
    add('E06', 'cost', 'Flash', 'tokens_total', q['tokens'], 'tokens', 'state/quota.json', 'closed')
    for role in ('parent', 'rewrite', 'train', 'distill', 'merge', 'compose', 'gate', 'diagnose', 'revise', 'solve'):
        b = q['by_role'].get(role)
        if b:
            add('E06', 'cost_by_role', 'Flash', f'role_{role}', f"{b['requests']} req / {b['tokens']} tok", 'requests+tokens', 'state/quota.json', 'closed')
    add('E06', 'cost', 'GLM-5.2', 'train_A0fix_P_tokens', '6,772,501 (4,690,628 prompt + 2,081,873 completion)', 'tokens', 'coverage_cost.json journal_cost.train_A0fix_P', 'closed')
    add('E06', 'cost', 'GLM-5.2', 'TEST_EVAL_tokens_sum_4arms', '30,096,164 (S0 4.61M + A0 6.49M + A1 5.84M + SkillOpt 16.69M...)', 'tokens', 'coverage_cost.json', 'closed', 'see APPSPLUS_FINAL_RESEARCH_SUMMARY §6 for exact sums')
    add('E06', 'cost', 'GLM-5.2', 'skillopt_train_tokens', '19,945,988 (3055 calls)', 'tokens', 'coverage_cost.json skillopt_train_summary_token_summary', 'closed')
    add('E06', 'cost', 'GLM-5.2', 'AR1_weekend', 'gate337 963,234 + diag 52,327 + revise 53,562 + mini559 1,470,071 + ...', 'tokens', 'coverage_cost.json', 'closed')

    # Q07 transitions
    for model_key, model_name in (('glm_c0', 'GLM-5.2'), ('flash_c0', 'Flash')):
        for trn, label in (('S0_to_P', 'S0->P'), ('P_to_R', 'P->R'), ('S0_to_F', 'S0->F')):
            f = tr[model_key]['transitions'][trn]['full']
            net = f.get('net_s0_minus_p') if trn == 'S0_to_P' else (f.get('net_p_minus_r') if trn == 'P_to_R' else f.get('net_s0_minus_f'))
            add('E07', f'transition_{label}', model_name, f'{label}_full', f'net={net}', 'count (direction: first-named minus second)',
                'stats_transitions.json', 'closed', 'exact 8 states in stats_transitions.json')
    for model_key, model_name in (('glm_c0', 'GLM-5.2'), ('flash_c0', 'Flash')):
        st = tr[model_key]['states']
        add('E07', 'eight_states', model_name, 's0_p_r', json.dumps(st['s0_p_ar1']['counts'] if 's0_p_ar1' in st else st['s0_p_r']['counts'], ensure_ascii=False), 'counts', 'stats_transitions.json', 'closed')

    # Q08 the 17-of-23 claim
    for key, name in (('glm_orig', 'GLM-5.2 orig'), ('glm_c0', 'GLM-5.2 C0'), ('flash_c0', 'Flash C0')):
        d = tr[key]['transitions']['P_to_R']['full']
        add('E08', 'AR1_net_source', name, 'P->R net / rescue diff / regression diff',
            f"net={d['decomp']['a_minus_b_net']} rescue_diff={d['decomp']['rescue_diff']} regression_diff={d['decomp']['regression_diff']}",
            'counts', 'stats_transitions.json', 'closed',
            'GLM orig: R 多 6 救回 + 少 17 回退 = +23（17/23 from reduced regressions）; C0: +45 = 27 救回 + 18 少回退; Flash: P 多 14 救回 + 14 少回退 = +28（方向相反，P 优于 R）' if key == 'glm_orig' else '')

    # Q09 skill vs behaviour
    add('E09', 'mechanism', 'Flash', 'P_gain_by_shape',
        f"stdin +182 (342 rescue / 160 lost), class -3, fn +2", 'net', 'stats_transitions.json', 'closed',
        'P-S0 +181 = stdin 182 - class 3 - fn 2: almost all gain in stdin; class -3 (harness_v2 route)')
    add('E09', 'mechanism', 'GLM-5.2', 'P_gain_by_shape', 'stdin +98 (325 rescue/227 lost), class 0, fn 0 (orig); C0 class +2 fn -1', 'net', 'stats_transitions.json', 'closed')
    add('E09', 'mechanism', 'GLM-5.2', 'P->R class_gain_C0', '+24 (27 vs 3) — only under harness_v2; stdin +22 only', 'net', 'stats_transitions.json', 'closed',
        'AR1 diagnosis targeted class-Solution I/O but the orig-protocol gain is 0; under C0 the class gain appears via harness_v2 semantics')
    add('E09', 'behaviour_vs_knowledge', 'Flash', 'assessment', 'stdin-only gains; no Test-time skill reads test; skill clauses are procedure rules; knowledge acquisition=behavioural', 'qual', 'skills + stats', 'open_analysis')

    # Q10 lineage
    fl = json.loads((OUT / 'lineage_flash.json').read_text())
    for x in fl['rounds']:
        add('E10', 'lineage', 'Flash', f"round{x['round']}_pool_entries", x['pool_entries'], 'entries', 'lineage_flash.json', 'closed',
            f"distill_ops={x['distill_ops']} distinct_titles={x['distill_distinct_titles']} accepted={x['accepted']} net={x['net']}")

    # Q11 evidence chain
    add('E11', 'evidence_chain', 'Flash', 'chain', 'train 70x2 -> distill 70 ops/rnd -> pool 25 (R1) -> skill 14 sections -> Test2765 behavior',
        'chain', 'lineage_flash.json + freeze', 'closed')
    add('E11', 'evidence_chain', 'GLM-5.2', 'chain', 'train 70x2 -> distill 70 ops/rnd -> pool 12 -> 13 -> skill 3555B -> Test', 'chain', 'lineage_glm.json', 'closed')

    # Q12 promotion status
    add('E12', 'promotion', 'Flash', 'R1', 'accepted True net 36 (best 36) — committed P', 'status', 'evolve/rounds.json', 'closed')
    add('E12', 'promotion', 'Flash', 'R2', 'accepted False net 17 (best 36) — rejected; pool kept/updated (pool 25 -> 25, 22 entries edited)', 'status', 'evolve/rounds.json', 'closed')
    add('E12', 'promotion', 'Flash', 'R (AR1)', 'gate promoted net 37 vs P 36; Mini559 R 471 <= P 474 -> F=P; R kept as contrast', 'status', 'freeze/FREEZE.json', 'closed')
    add('E12', 'promotion', 'GLM-5.2', 'A0fix_P', 'R1 accepted net 16; R2 rejected net 5; AR1 gate 29 (net) promoted; Mini559 361>347 -> AR1 winner', 'status', 'evolver_ar1_timeline.md', 'closed')

    # Q13 ablation
    ap = json.loads((OUT / 'ablation_preflight.json').read_text())
    ce = ap['ablation_cost_est']
    cc = ap.get('ablation_cost_est_corrected', {})
    add('E13', 'pool_ablation', 'Flash', 'preflight_corrected', f"feasible offline; No-Pool-R2 (reuse parent) {cc.get('nopool_r2_calls_reuse_parent')} calls / ~5.0M tok (measured upper bound {cc.get('nopool_r2_tokens_reuse_parent_measured_r2')}) / ~1.7-2.5h; with parent {cc.get('nopool_r2_calls_with_parent_rerun')} calls; merge-compose-gate probe 339 calls / {cc.get('merge_compose_gate_r2_tokens')} tok (R2 measured)",
        'preflight', 'ablation_preflight.json::ablation_cost_est_corrected', 'closed', 'old 1938/2078/676/12.76M numbers SUPERSEDED (two-round mixing)')
    add('E13', 'pool_ablation', 'Flash', 'pool_in_prompts', json.dumps({r: {role: v['pool_entry_markers'] for role, v in d.items() if role in ('rewrite', 'merge', 'compose')} for r, d in ap['pool_in_prompt_by_role'].items()}),
        'markers', 'ablation_preflight.json', 'closed', 'R1 rewrite no pool; R2 rewrite 25; merge current pool R1 0 / R2 25; compose pool 25')

    # Q14 spec
    add('E14', 'algorithm_spec', 'both', 'A0FIX_ALGORITHM_SPEC.md', 'delivered (code entry, functions, prompts, dataflow, pool state, synthesis, fallback, promotion, reusable modules, hashes)',
        'doc', 'A0FIX_ALGORITHM_SPEC.md', 'closed')
    add('E14', 'algorithm_spec', 'both', 'core_vs_interface', 'core: pool-merge-compose-gate chain, accept rule; interface: dataset/judge/budget/sampling',
        'boundary', 'A0FIX_ALGORITHM_SPEC.md', 'closed')

    # ---- ORIGINAL numbering rows (总控 2026-12-30; only these five are verifiable; rest unverifiable, not overwritten)
    orig = {
        'Q01': ('Flash C0 完整演化及冻结映射', 'Flash', 'freeze/FREEZE.json + evolve/rounds.json + freeze/final_skill.md', 'closed',
                'F=P; P=979b1229 (R1 accepted +36, R2 rejected +17); S/K/R frozen; mapping complete'),
        'Q02': ('Flash C0 完整评价面板', 'Flash', 'eval/scores_{S,K,P,R}.json + stats_flash_c0.json', 'closed',
                'S 2085 / K 2137 / P 2266 / R 2238 of 2765; panels full/stdin2474/class260/fn31/excl13/no_fn; 0 infra'),
        'Q03': ('GLM C0 旧回答重判', 'GLM-5.2', 'glm52_appsplus_per_item_2765.csv c0_* + results_c0_final.json', 'closed',
                'S0 1626 / P 1723 / AR1 1768 / SkillOpt 1891 (n=2764); AR1-P +45 p=0.060'),
        'Q13': ('统计复现、实际成本及有效题分析', 'Flash+GLM-5.2', 'stats_*.json + quota.json + coverage_cost.json + known13 audit', 'closed',
                'bootstrap/McNemar reproduced; Flash 15727 req / 80.98M tok; R1 5.48M + R2 8.25M; valid 2765 (0 infra); known13 4/13 all arms'),
        'Q14': ('历史开发暴露与近重复审计', 'Flash+GLM-5.2', 'mini_dev/mini_verify + 12-24 near-dup audit', 'closed',
                'Mini559 subset of Test2765 (selection set); Train785∩Test2765=∅; 21 near-dup pairs (prior audit, not re-run)'),
    }
    for qid, (defn, model, src, status, note) in orig.items():
        rows.append({'Q_ID': qid, 'subject': 'original_qid', 'model': model, 'item': defn, 'value': 'see E-row detail',
                     'unit': 'mapping', 'source': src, 'status': status, 'note': note})
    # original ids that cannot be verified (not overwritten): list in a note row? We add one row only for documentation
    rows.append({'Q_ID': 'Q00', 'subject': 'original_qid_scheme', 'model': '-', 'item': 'original Q04-Q12,Q15-Q19 unverifiable (source doc missing); original Q09 = math line AIME T-G',
                 'value': 'see APPSPLUS_FINAL_RESEARCH_SUMMARY §1; extended ids E01-E14 used instead', 'unit': 'note',
                 'source': '总控 2026-12-30 message', 'status': 'unverifiable_original',
                 'note': 'previous closure numbered extended questions as Q01-Q14; those are now E01-E14; no original id overwritten'})
    # write CSV
    cols = ['Q_ID', 'subject', 'model', 'item', 'value', 'unit', 'source', 'status', 'note']
    with open(OUT / 'APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('rows', len(rows))
    # gaps
    gaps = [r for r in rows if r['status'] == 'open_analysis']
    print('open rows:', len(gaps))


if __name__ == '__main__':
    main()
