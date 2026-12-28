#!/usr/bin/env python3
"""Q1: where does AR1's gain come from (decomposition). 0 API calls.

Inputs: results_glm.json (dev559 pairs, repeat sampling), perl-item token data.
Comparisons:
  * AR1 dev-vs-P hist on the 559 dev set split by the 3 categories used in the diagnosis
    evidence (S0 reference available on 559): S0-hard (S0 fail) vs S0-easy.
  * AR1 improvement over P on all 559 vs S0/A0/A1 crossing.
  * gate337: net by S0 bucket (S0 fail -> rescues; S0 pass -> regressions).
Writes out/q1_decomposition.json
"""
import json, csv, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def load_rows(p):
    return list(csv.DictReader(open(p)))


def paired_counts(a, b, qs):
    n = len(qs)
    x = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    y = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    return {'n': n, 'a_only': x, 'b_only': y, 'net': x - y, 'a': sum(a[q] for q in qs), 'b': sum(b[q] for q in qs)}


def main():
    dev = load_rows(DATA / 'eval_glm_dev.csv')
    def col(c):
        return {r['qid']: int(r[c]) for r in dev if r.get(c) in ('0', '1')}
    ar1d = col('ar1_dev(weekend mini559)'); ar1f = col('ar1_formal(559rt)'); pf = col('p_formal(559rt)')
    ph = col('p_dev_historical'); s0 = col('s0_formal_test'); a0 = col('a0_formal_test'); so = col('skillopt_formal_test')
    qs = [r['qid'] for r in dev]
    out = {}
    # buckets by S0 status
    for name, bucket in [('S0_fail(need rescue)', [q for q in qs if s0[q] == 0]), ('S0_pass(protect)', [q for q in qs if s0[q] == 1])]:
        out[name] = {
            'ar1_dev_vs_p_hist': paired_counts(ar1d, ph, bucket),
            'ar1_dev_vs_s0': paired_counts(ar1d, s0, bucket),
            'ar1_formal_vs_p_formal': paired_counts(ar1f, pf, bucket),
            'ar1_formal_vs_s0': paired_counts(ar1f, s0, bucket),
            'ar1_dev-vs-s0 net decomposed': {
                'depth': {'a': sum(ar1d[q] for q in bucket), 'b': sum(s0[q] for q in bucket), 'n': len(bucket)},
            },
            'rates': {'ar1_dev': sum(ar1d[q] for q in bucket) / len(bucket), 'ar1_formal': sum(ar1f[q] for q in bucket) / len(bucket),
                      'p_formal': sum(pf[q] for q in bucket) / len(bucket), 's0': sum(s0[q] for q in bucket) / len(bucket),
                      'skillopt': sum(so[q] for q in bucket) / len(bucket), 'a0': sum(a0[q] for q in bucket) / len(bucket)},
        }
    # 2x2 "level shift": AR1 gain over P hist and formal
    out['overall'] = {'n': len(qs), 'ar1_dev': sum(ar1d.values()), 'ar1_formal': sum(ar1f.values()), 'p_hist': sum(ph.values()), 'p_formal': sum(pf.values()),
                      's0': sum(s0.values()), 'a0': sum(a0.values()), 'skillopt': sum(so.values())}
    # Is AR1's improvement on S0-fail items larger than SkillOpt's over S0 there?
    sf = [q for q in qs if s0[q] == 0]; sp = [q for q in qs if s0[q] == 1]
    out['skillopt_decomp'] = {'S0_fail': paired_counts(so, s0, sf), 'S0_pass': paired_counts(so, s0, sp)}
    out['ar1_dev_decomp'] = {'S0_fail': paired_counts(ar1d, s0, sf), 'S0_pass': paired_counts(ar1d, s0, sp)}
    # Formal test decomposition on full 2765 using test2765_arms.csv
    t = load_rows(DATA / 'test2765_arms.csv')
    tm = {r['qid']: r for r in t}
    qa = [q for q in tm if tm[q]['ar1'] in ('0', '1') and tm[q]['p'] in ('0', '1')]
    A = {q: int(tm[q]['ar1']) for q in qa}; P = {q: int(tm[q]['p']) for q in qa}; S = {q: int(tm[q]['s0']) for q in qa}
    K = {q: int(tm[q]['skillopt']) for q in qa if tm[q]['skillopt'] in ('0', '1')}
    out['test2765'] = {
        'AR1_on_S0fail': paired_counts(A, S, [q for q in qa if S[q] == 0]),
        'P_on_S0fail': paired_counts(P, S, [q for q in qa if S[q] == 0]),
        'AR1_on_S0pass': paired_counts(A, S, [q for q in qa if S[q] == 1]),
        'P_on_S0pass': paired_counts(P, S, [q for q in qa if S[q] == 1]),
        'AR1_on_S0fail_P_fail': paired_counts(A, P, [q for q in qa if S[q] == 0 and P[q] == 0]),
    }
    ks = sorted(K)
    out['test2765']['SkillOpt_on_S0fail'] = paired_counts(K, S, [q for q in ks if S[q] == 0])
    out['test2765']['SkillOpt_on_S0pass'] = paired_counts(K, S, [q for q in ks if S[q] == 1])
    out['test2765']['AR1_on_S0fail_and_Pfail'] = paired_counts(A, P, [q for q in qa if S[q] == 0 and P[q] == 0])
    # among S0-fail items rescued by AR1 vs by P, overlap
    rf = [q for q in qa if S[q] == 0 and A[q] == 1]; rfp = [q for q in qa if S[q] == 0 and P[q] == 1]
    out['test2765']['S0fail_rescued_by_AR1'] = len(rf); out['test2765']['S0fail_rescued_by_P'] = len(rfp); out['test2765']['overlap'] = len(set(rf) & set(rfp))
    out['test2765']['S0fail_rescued_by_SkillOpt'] = len([q for q in ks if S[q] == 0 and K[q] == 1])
    (HERE / 'out/q1_decomposition.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
