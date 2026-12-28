#!/usr/bin/env python3
"""Analysis + report generation for the APPS-Plus weekend (A0fix-AR1).  Pure offline (0 API).

Reads: W/gate/gate_row.json, W/mini559/AR1/result.json, W/selection.json, W/freeze/FREEZE.json,
       W/mini241/*, W/test1965/*, W/test559rt/*, W/verify241_parent/*, W/ablation/direct/*,
       historical TEST_EVAL result_*.json and mini baseline scores; all journals for cost.
Writes: W/gate.csv, dev.csv, verify241.csv, test.csv, paired.csv, main_table.csv, paper_tables.tex,
        cost.csv, exposure.csv, main_table.json and WEEKEND_REPORT.md (summary).
"""
from __future__ import annotations

import json, math, sqlite3, sys, time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
W = ROOT / 'outputs/weekend_20261226/appsplus'
TEST_EVAL = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
MB = ROOT / 'outputs/stage5_mini_benchmark'
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, '/data/zhuldz/skillopt')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def lj(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return d


def hard_from_scores(scores):
    out = {}
    for q, v in (scores or {}).items():
        if isinstance(v, dict):
            if v.get('agent_ok') and not v.get('infra') and v.get('hard') in (0, 1):
                out[str(q)] = int(v['hard'])
        elif v in (0, 1):
            out[str(q)] = int(v)
    return out


def hist_test_maps():
    m = {}
    for arm in ('s0', 'a0', 'a1', 'skillopt'):
        r = lj(TEST_EVAL / f'result_{arm}.json')
        if r:
            m[arm] = hard_from_scores(r['scores'])
    return m


def baseline_mini():
    dev = lj(MB / 'mini_dev_baseline_scores.json')['arms']
    ver = lj(MB / 'mini_verify_baseline_scores.json')['arms']
    return {k: hard_from_scores(v) for k, v in dev.items()}, {k: hard_from_scores(v) for k, v in ver.items()}


def p_dev_map():
    r = lj(ROOT / 'outputs/stage5_a2_main_v1/mini_eval/A0fix_dev/result.json')
    return hard_from_scores(r['scores']) if r else {}


def paired(a, b, qids=None):
    """a - b on common valid qids: counts, diff, bootstrap CI (10000, seed 42), exact McNemar."""
    import numpy as np
    qs = sorted(set(a) & set(b) & (set(qids) if qids is not None else set(a)))
    if not qs:
        return None
    a_only = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    b_only = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    neither = sum(1 for q in qs if a[q] == 0 and b[q] == 0)
    n = len(qs)
    d = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(42)
    vals = d[rng.integers(0, n, size=(10000, n))].mean(axis=1) * 100
    lo, hi = np.percentile(vals, [2.5, 97.5])
    nn = a_only + b_only; m = min(a_only, b_only)
    if nn == 0:
        p = 1.0
    else:
        lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1)
        term = 1.0; rsum = 1.0
        for j in range(1, m + 1):
            term *= (m - (j - 1)) / (nn - m + j); rsum += term
        lp = math.log(2.0) + lc + math.log(rsum) - nn * math.log(2.0)
        p = 1.0 if lp >= 0 else min(1.0, math.exp(lp))
    ah = sum(a[q] for q in qs); bh = sum(b[q] for q in qs)
    return {'n': n, 'a_hard': ah, 'b_hard': bh, 'a_rate': ah / n, 'b_rate': bh / n,
            'a_only': a_only, 'b_only': b_only, 'both': both, 'neither': neither,
            'net': ah - bh, 'diff_pp': 100.0 * (ah - bh) / n,
            'ci_lo_pp': float(lo), 'ci_hi_pp': float(hi), 'mcnemar_p': p}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _w(path):
    return lj(path)


def collect():
    """Assemble all arm maps per panel."""
    panels = {}
    # Gate
    g = _w(W / 'gate' / 'gate_row.json')
    panels['gate'] = g
    # Mini559 dev
    dev_b, ver_b = baseline_mini()
    a = _w(W / 'mini559' / 'AR1' / 'result.json')
    dev = {}
    dev['s0'] = dev_b.get('s0', {}); dev['a0'] = dev_b.get('a0', {}); dev['skillopt'] = dev_b.get('skillopt', {})
    dev['P'] = p_dev_map()
    dev['AR1'] = hard_from_scores(a['scores']) if a else {}
    panels['dev'] = dev
    # Mini241 verify
    fr = _w(W / 'freeze' / 'FREEZE.json') or {}
    winner = fr.get('winner')
    ver = {'s0': ver_b.get('s0', {}), 'a0': ver_b.get('a0', {}), 'skillopt': ver_b.get('skillopt', {})}
    arm = 'WIN' if winner == 'P' else 'AR1'
    r241 = _w(W / 'mini241' / arm / 'result.json')
    if r241:
        ver[arm if winner == 'AR1' else 'P'] = hard_from_scores(r241['scores'])
    pp = _w(W / 'verify241_parent' / 'P' / 'result.json')
    if pp:
        ver['P'] = hard_from_scores(pp['scores'])
    panels['verify241'] = ver
    # Test1965 / test559rt / full
    ht = hist_test_maps()
    test = {'s0': ht.get('s0', {}), 'a0': ht.get('a0', {}), 'skillopt': ht.get('skillopt', {})}
    p_test = _w(W / 'parent_control_1965' / 'P' / 'result.json')
    if p_test:
        pm = hard_from_scores(p_test['scores'])
        p_rt = _w(W / 'parent_control_559rt' / 'Pr' / 'result.json')
        if ver.get('P'): pm.update(ver['P'])
        if p_rt: pm.update(hard_from_scores(p_rt['scores']))
        test['P'] = pm
    t1965 = _w(W / 'test1965' / arm / 'result.json')
    if t1965:
        test['AR1' if winner == 'AR1' else 'P'] = hard_from_scores(t1965['scores'])
    t559 = _w(W / 'test559rt' / (arm + 'r') / 'result.json')
    if t559:
        test[('AR1r' if winner == 'AR1' else 'Pr')] = hard_from_scores(t559['scores'])
    panels['test'] = test
    panels['freeze'] = fr
    return panels


def main():
    panels = collect()
    fr = panels.get('freeze') or {}
    winner = fr.get('winner') or (lj(W / 'selection.json', {}).get('decision', {}) or {}).get('winner')
    sel = lj(W / 'selection.json', {})
    lines = []
    # ---- dev.csv
    dev = panels['dev']
    dev_pairs = []
    if dev.get('AR1'):
        for name in ('P', 's0', 'a0', 'skillopt'):
            if dev.get(name):
                st = paired(dev['AR1'], dev[name])
                if st:
                    st.update({'panel': 'mini559_dev', 'a': 'AR1', 'b': name}); dev_pairs.append(st)
    import csv
    with open(W / 'dev.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'n_valid', 'hard', 'rate', 'wilson_lo', 'wilson_hi'])
        for k, m in dev.items():
            if m:
                lo, hi = wilson(sum(m.values()), len(m))
                w.writerow([k, len(m), sum(m.values()), round(sum(m.values()) / len(m), 4), round(lo, 4), round(hi, 4)])
    # ---- gate.csv
    g = panels.get('gate') or {}
    with open(W / 'gate.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'p_net', 'p_hard', 'promoted', 'same_as_P'])
        w.writerow([g.get('n'), g.get('hard_pass'), g.get('rescues'), g.get('regressions'), g.get('uncertain'), g.get('net'),
                    16, 223, g.get('promoted'), g.get('same_as_P')])
    # ---- verify241.csv
    ver = panels['verify241']
    with open(W / 'verify241.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'n_valid', 'hard', 'rate'])
        for k, m in ver.items():
            if m:
                w.writerow([k, len(m), sum(m.values()), round(sum(m.values()) / len(m), 4)])
    # ---- test.csv (full 2765 where available)
    test = panels['test']
    allq = list(test['s0'].keys())
    with open(W / 'test.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'n_valid', 'hard', 'rate'])
        for k, m in test.items():
            if m:
                dens = [q for q in allq if q in m]
                w.writerow([k, len(dens), sum(m[q] for q in dens), round(sum(m[q] for q in dens) / max(1, len(dens)), 4)])
    # ---- paired.csv for all panels & pairs involving AR1/winner
    rows = []
    rows += dev_pairs
    for name in ('P', 's0', 'a0', 'skillopt'):
        if ver.get('AR1') and ver.get(name):
            st = paired(ver['AR1'], ver[name]); st.update({'panel': 'mini241_verify', 'a': 'AR1', 'b': name}); rows.append(st)
    if test.get('AR1') or test.get('AR1r'):
        # Full Test2765 for the frozen winner = mini241 (first slice) + test1965 + test559rt
        full_ar = {}
        if ver.get('AR1'): full_ar.update(ver['AR1'])
        if test.get('AR1'): full_ar.update(test['AR1'])
        if test.get('AR1r'): full_ar.update(test['AR1r'])
        if full_ar and test.get('s0'):
            for name in ('s0', 'a0', 'skillopt', 'P'):
                if test.get(name) and len(test[name]) == len(allq):
                    st = paired(full_ar, test[name]); st.update({'panel': 'test2765', 'a': 'AR1' if winner == 'AR1' else 'winner', 'b': name}); rows.append(st)
            # Mini800-external 1965 only
            rest = [q for q in allq if q not in set(dev_b_qids()) and q not in set(ver_b_qids())]
            for name in ('s0', 'a0', 'skillopt', 'P'):
                if test.get(name):
                    st = paired(full_ar, test[name], qids=rest); st.update({'panel': 'test1965_nonMini800', 'a': 'AR1', 'b': name}); rows.append(st)
    with open(W / 'paired.csv', 'w', newline='') as f:
        cols = ['panel', 'a', 'b', 'n', 'a_hard', 'b_hard', 'a_rate', 'b_rate', 'a_only', 'b_only', 'both', 'neither', 'net', 'diff_pp', 'ci_lo_pp', 'ci_hi_pp', 'mcnemar_p']
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    # ---- main_table.csv
    mt = []
    def add(panel_tier, arm, n, k, source):
        mt.append({'tier': panel_tier, 'arm': arm, 'n': n, 'hard': k, 'rate': round(k / max(1, n), 4), 'source': source})
    for k in ('s0', 'a0', 'P', 'skillopt', 'AR1'):
        if dev.get(k): add('dev_mini559', k, len(dev[k]), sum(dev[k].values()), 'mini_dev (559) + historical baselines/P')
    for k in ('s0', 'a0', 'P', 'AR1', 'skillopt'):
        if ver.get(k): add('verify_mini241', k, len(ver[k]), sum(ver[k].values()), 'mini_verify (241) frozen replay')
    if test.get('AR1') and test.get('AR1r'):
        full_ar = {}
        if ver.get('AR1'): full_ar.update(ver['AR1'])
        full_ar.update(test['AR1']); full_ar.update(test['AR1r'])
        add('test2765_full', 'AR1', len(full_ar), sum(full_ar.values()), 'AR1: mini241 + test1965 + AR1r on 559 (formal re-test)')
        add('test1965_nonMini800', 'AR1', len(test['AR1']), sum(test['AR1'].values()), 'AR1 on 1965 non-Mini800')
        add('test559_formal_retest', 'AR1r', len(test['AR1r']), sum(test['AR1r'].values()), 'AR1 formal K=1 re-test on Mini800 559')
        if test.get('AR1r'):
            dev_m = dev.get('AR1', {})
            add('dev_mini559', 'AR1_dev', len(dev_m), sum(dev_m.values()), 'development score on 559 (selection set; not formal)')
            ht = hist_test_maps()
            dq = dev_b_qids()
            for nm, mp in (('S0_hist_on559', ht.get('s0', {})), ('A0_hist_on559', ht.get('a0', {})), ('SkillOpt_hist_on559', ht.get('skillopt', {}))):
                mm = {q: mp[q] for q in dq if q in mp}
                add('test559_formal_retest', nm, len(mm), sum(mm.values()), 'historical arm on Mini800 559 (same qids; from Test result_*.json)')
    for k in ('s0', 'a0', 'skillopt', 'P'):
        if test.get(k) and len(test[k]) == len(allq):
            add('test2765_full', k, len(test[k]), sum(test[k].values()), 'formal Test2765 (historical result or P control)')
    with open(W / 'main_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['tier', 'arm', 'n', 'hard', 'rate', 'source']); w.writeheader(); w.writerows(mt)
    # ---- TeX main table
    tex = [r'\begin{table}[t]\centering', r'\caption{LiveMath...}']
    tex = [r'% APPS-Plus weekend main table (auto-generated ' + now() + ')',
           r'\begin{tabular}{llrrr}', r'\toprule',
           r'Panel & Arm & n & Hard pass & Rate (\%) \\', r'\midrule']
    for r in mt:
        tex.append(f"{r['tier']} & {r['arm']} & {r['n']} & {r['hard']} & {100*r['rate']:.2f} \\\\")
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (W / 'paper_tables.tex').write_text('\n'.join(tex) + '\n')
    # ---- cost.csv from journals
    arm = 'WIN' if winner == 'P' else 'AR1'
    cos = []
    def jcost(name, db):
        db = Path(db)
        if not db.exists():
            return None
        con = sqlite3.connect(db)
        try:
            rows = con.execute("select id, status, response from calls").fetchall()
        except Exception:
            return None
        n = len(rows); ok = 0; infra = 0; pt = ct = 0; lat = 0.0
        for id_, st, resp in rows:
            if not resp: continue
            r = json.loads(resp)
            if r.get('infra'): infra += 1; continue
            ok += 1
            u = r.get('usage') or {}
            pt += u.get('prompt_tokens', 0) or 0; ct += u.get('completion_tokens', 0) or 0
            lat += r.get('_latency_s', 0) or 0
        return {'module': name, 'calls': n, 'receipts_ok': ok, 'infra': infra, 'prompt_tokens': pt, 'completion_tokens': ct,
                'sum_latency_s': round(lat, 1)}
    for nm, db in [('diagnosis', W / 'diagnosis' / 'journal.sqlite'), ('revision', W / 'diagnosis' / 'revise_journal.sqlite'),
                   ('gate337', W / 'gate' / 'journal.sqlite'), ('mini559', W / 'mini559' / 'AR1' / 'journal.sqlite'),
                   ('mini241', W / 'mini241' / arm / 'journal.sqlite'), ('test1965', W / 'test1965' / arm / 'journal.sqlite'),
                   ('test559r', W / 'test559rt' / (arm + 'r') / 'journal.sqlite'),
                   ('P_verify241', W / 'verify241_parent' / 'P' / 'journal.sqlite'),
                   ('P_test1965', W / 'parent_control_1965' / 'P' / 'journal.sqlite'),
                   ('P_test559r', W / 'parent_control_559rt' / 'Pr' / 'journal.sqlite'),
                   ('direct', W / 'ablation' / 'direct' / 'journal.sqlite'),
                   ('direct_mini559', W / 'ablation' / 'direct' / 'mini559' / 'DIRECT' / 'journal.sqlite')]:
        c = jcost(nm, db)
        if c: cos.append(c)
    with open(W / 'cost.csv', 'w', newline='') as f:
        cols = ['module', 'calls', 'receipts_ok', 'infra', 'prompt_tokens', 'completion_tokens', 'sum_latency_s']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(cos)
    # ---- exposure.csv (static + known)
    exp = [('train_evidence', 24, 'A0fix main_v1 R2 parent calls; all from Train785; disjoint from Gate337/Mini/Test'),
           ('gate337', 337, 'historical Val subset; used for training-promotion decision only'),
           ('mini559', 559, 'Mini dev; heavy development exposure (P 347 historical; AR1 one-shot)'),
           ('mini241', 241, 'Mini verify; NOT used for any candidate selection; first slice of the formal eval batch'),
           ('test1965', 1965, 'Test2765 minus Mini800; nominal development-unexposed but still Test; used for formal result'),
           ('test559_rt', 559, 'formal K=1 re-test of Mini800 (separate arm; never used to choose)'),
           ('historical_exposure', 0, 'Mini559 was designed via dev/verify split from Test N800 candidates; SkillOpt/A0/S0 historically evaluated on full Test2765 => all 2765 disclosed as historically exposed to baselines; AR1/P exposures differ')]
    with open(W / 'exposure.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'n', 'exposure_note']); w.writerows(exp)
    # ---- report
    write_report(panels, rows, mt, cos, winner, sel)
    print('analyze done: main_table rows', len(mt), 'paired rows', len(rows))


def dev_b_qids():
    return lj(MB / 'mini_dev.json', {}).get('qids', [])


def ver_b_qids():
    return lj(MB / 'mini_verify.json', {}).get('qids', [])


def write_report(panels, rows, mt, cos, winner, sel):
    fr = panels.get('freeze') or {}
    sel2 = sel.get('decision', {}) if isinstance(sel, dict) else {}
    L = []
    L.append('# WEEKEND_REPORT — APPS-Plus 20261226-27 (A0fix-AR1)')
    L.append('')
    L.append(f'生成: {now()}  | T0: 2026-12-25 18:17 CST  | 截止: 2026-12-27 10:25 UTC')
    L.append('')
    L.append(f'**结论**: 冻结技能 = **{winner or "?"}**（{fr.get("final_skill_sha256", "")[:12]}）；规则: Gate337 + Mini559 预注册规则（{sel2.get("rule", "")}）。')
    L.append('')
    L.append('## 1. 主表 (hard pass@1)')
    L.append('| tier | arm | n | hard | rate | source |')
    L.append('|---|---|---|---|---|---|')
    for r in mt:
        L.append(f"| {r['tier']} | {r['arm']} | {r['n']} | {r['hard']} | {r['rate']*100:.2f}% | {r['source']} |")
    L.append('')
    L.append('## 2. 配对 (a-b; 共同有效题; bootstrap 10000 seed42; exact McNemar)')
    L.append('| panel | a | b | n | a | b | a_only | b_only | diff_pp | CI95 | p |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        L.append(f"| {r['panel']} | {r['a']} | {r['b']} | {r['n']} | {r['a_hard']} | {r['b_hard']} | {r['a_only']} | {r['b_only']} | "
                 f"{r['diff_pp']:+.2f} | [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | {r['mcnemar_p']:.2e} |")
    L.append('')
    L.append('## 3. Gate337')
    g = panels.get('gate') or {}
    L.append(f"- n={g.get('n')} hard_pass={g.get('hard_pass')} → rate {100*(g.get('hard_pass') or 0)/max(1,g.get('n') or 337):.2f}% (P: 223/337 = 66.17%)")
    L.append(f"- rescues(S0-fail)→pass={g.get('rescues')}, regressions(S0-pass)→fail={g.get('regressions')}, uncertain={g.get('uncertain')}, net={g.get('net')} (P net +16)")
    L.append(f"- promoted={g.get('promoted')} ({g.get('promoted_reason', '')})")
    L.append('')
    L.append('## 4. 成本 (tokens by module, from journals)')
    L.append('| module | calls | ok | infra | prompt_tokens | completion_tokens |')
    L.append('|---|---|---|---|---|---|')
    for c in cos:
        L.append(f"| {c['module']} | {c['calls']} | {c['receipts_ok']} | {c['infra']} | {c['prompt_tokens']} | {c['completion_tokens']} |")
    L.append('')
    L.append('## 5. 交付文件')
    for f in ['preregistration.md', 'gate.csv', 'dev.csv', 'verify241.csv', 'test.csv', 'paired.csv', 'main_table.csv',
              'paper_tables.tex', 'cost.csv', 'exposure.csv', 'evidence/evidence_manifest.csv', 'diagnosis/diagnosis_output.txt',
              'diagnosis/candidate_AR1.md', 'diagnosis/skill_diff_vs_P.txt', 'freeze/FREEZE.json', 'events.jsonl', 'STATUS.md', 'RUNBOOK.md']:
        L.append(f'- `{f}`')
    (W / 'WEEKEND_REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
