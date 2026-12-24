#!/usr/bin/env python3
"""Write a local-only report from completed revision-v1 receipts."""
import json
from pathlib import Path
import sqlite3

import skill_exec_revision_v1 as M

OUT = M.OUT
R,S = M.R,M.S


def counters(folder):
    f = folder/'requests.sqlite'
    with sqlite3.connect(f.resolve().as_uri()+'?mode=ro',uri=True) as d:
        return dict(zip(('receipts','tokens','infra','length','unresolved'),d.execute('''
            select count(case when status='receipt' then 1 end),
                coalesce(sum(json_extract(response,'$.usage.total_tokens')),0),
                count(json_extract(response,'$.infra')),
                count(case when json_extract(response,'$.finish_reason')='length' then 1 end),
                count(case when status='reserved' then 1 end) from calls''').fetchone()))


def render():
    result = S.load(OUT/'result.json')
    verdicts = S.load(OUT/'final/finished.json')
    feedback = S.load(OUT/'evidence.json')
    out = ['# GLM 执行反馈修订：真实 Train 开发对照', '',
           f"方向 {result['direction']}；E0 = `{result['draft']}`。24 题，每题两槽，同一 GLM-5.2（Thinking off）和统一严格判题。先冻结技能再读取终评分数。此结果只作开发，不是历史未见，也不是独立训练重复。", '',
           '| 比较 | 参考 PASS / 槽 | 新技能 PASS / 槽 | 救回 / 回退 | 差值 pp（题级 CI） | 分槽净增益 |',
           '|---|---:|---:|---:|---|---|']
    comparisons = {f'{k} − S₀':v for k,v in result['vs_s0'].items()}
    comparisons.update({f'E2 − {k}':result.get(f'E2_minus_{k}') for k in ('E0','E1','SkillOpt')})
    for label,v in comparisons.items():
        if v:
            lo,hi=v['ci95_pp'];n=v['n_slots']
            out.append(f"| {label} | {v['base_pass']}/{n} | {v['candidate_pass']}/{n} | {v['rescue']} / {v['regress']} | {v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {v['net_by_rep']} |")
    out.extend(['','## 执行案例','',f"修订反馈分布：{result['feedback_case_counts']}。修订题未进入终评。"])
    for name in ('rescued','regressed','persistent_failure'):
        if feedback.get(name):
            row=feedback[name][0]
            a,b=row['parent'],row['draft']
            out.append(f"- 反馈 {name} #{row['id']}（{row['interface']}）：S₀ {a['observed_case_counts']} → E0 {b['observed_case_counts']}。")
    index = {(r['qid'],r['rep'],arm):r for r in verdicts['rows'] for arm in r['arms']}
    cases = {'rescued':[],'regressed':[]}
    for q,k,arm in index:
        if arm!='E2':continue
        a,b = index[q,k,'S0'],index[q,k,'E2']
        if a['hard']==b['hard']:continue
        cases['rescued' if b['hard'] else 'regressed'].append((q,k,a,b))
    for label,items in cases.items():
        counts = {q:sum(q==z[0] for z in items) for q,_,_,_ in items}
        for q,k,a,b in sorted(items,key=lambda z:(-counts[z[0]],z[0],z[1]))[:3]:
            out.append(f"- 终评 {label} #{q}（{a['task_type']}，槽 {k+1}）：S₀ {a['error_type'] or 'pass'} → E2 {b['error_type'] or 'pass'}；同方向 {counts[q]}/2 槽。")
    out.extend(['','## 成本和下一步',''])
    for k in ('feedback','edit','final'):
        out.append(f'- {k}：{counters(OUT/k)}')
    gate = (all(n>0 for n in result['vs_s0']['E2']['net_by_rep']) and result['E2_minus_E0']['net']>0
            and (result['direction']=='B' or result['E2_minus_E1']['net']>0))
    out.append(f"- 十轮统计入口：{'符合' if gate else '不符合'}；未启动。预留 Val64/Test 未读取。")
    if result['direction']=='A' and result['E2_minus_E1']['net']<=0:
        out.append('- 未观察到执行反馈相对无反馈二次改写的净优势；不能把改写本身或选中草案的收益记为反馈效应。下一步优先把反馈变成带适用条件的单一具体行为修正，并用不参与编辑的题确认是否同时保留救回和减少回退。')
    else:
        out.append('- 继续用相同控制设计定位收益来自新增救回还是能力保护；只有通过入口门及具备出站权限后才启动十轮。')
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    print(render(),end='')
