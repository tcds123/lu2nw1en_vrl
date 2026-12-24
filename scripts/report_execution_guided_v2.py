#!/usr/bin/env python3
"""Read-only analysis of v2 checkpoints (writes only a separate report)."""
from collections import Counter
from difflib import unified_diff
import json
from pathlib import Path
import re
import sqlite3

import skill_execution_guided_v2 as X

ROOT=X.ROOT


def load(p):
    return json.loads(p.read_text()) if p.is_file() else None


def stats():
    rows=[]
    for p in sorted(ROOT.rglob('requests.sqlite')):
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
            if not db.execute("select 1 from sqlite_master where name='provenance'").fetchone():
                continue
            sql="""select source,status,count(*),coalesce(sum(json_extract(response,'$.usage.total_tokens')),0),
                    count(json_extract(response,'$.infra')),sum(case when json_extract(response,'$.finish_reason')='length' then 1 else 0 end)
                    from calls join provenance using(id) group by 1,2"""
            for source,status,n,tokens,infra,length in db.execute(sql):
                rows.append(dict(ledger=str(p.parent.relative_to(ROOT)),source=source,status=status,n=n,tokens=tokens,infra=infra,length=length))
    return rows


def pair_rows(data,a,b):
    index={(r['qid'],r['rep'],arm):r for r in data['rows'] for arm in r['arms']}
    return [dict(qid=q,rep=k,interface=r['task_type'],from_hard=r['hard'],to_hard=index[q,k,b]['hard'],
                 from_error=r['error_type'],to_error=index[q,k,b]['error_type'],
                 from_cases=r['case_status'],to_cases=index[q,k,b]['case_status'])
            for (q,k,arm),r in index.items() if arm==a and r['hard']!=index[q,k,b]['hard']]


def rule_lines(text):
    return {re.sub(r'\s+',' ',s.strip().lower()) for s in text.splitlines() if s.lstrip().startswith(('-', '*'))}


def edits(texts,before,after):
    a,b=texts[before],texts[after]; sa,sb=rule_lines(a),rule_lines(b)
    return {'base_chars':len(a),'new_chars':len(b),'exact_retained_rules':len(sa&sb),
            'same_text_rules_removed':sorted(sa-sb),'same_text_rules_added':sorted(sb-sa),
            'diff':list(unified_diff(a.splitlines(),b.splitlines(),before,after,lineterm=''))}


def build():
    out={'cost':stats(),'P0':load(ROOT/'P0/report.json'),'multi':load(ROOT/'multi/report_v1.json'),
         'structured':load(ROOT/'multi/report_structured.json'),'evolution_entry':load(ROOT/'evolution/entry.json'),
         'evolution':load(ROOT/'evolution/report.json'),'changes':{},'edits':{},'extraction':{},'rounds':[]}
    p0=load(ROOT/'P0/finished.json')
    if p0:
        for a in ('S0','E0','E1','SkillOpt'):
            out['changes'][f'P0:{a}->E2']=pair_rows(p0,a,'E2')
    variants=load(ROOT/'multi/skills_structured.json') or load(ROOT/'multi/skills_v1.json') or {}
    first=load(ROOT/'multi/final_v1/finished.json')
    later=load(ROOT/'multi/final_structured/finished.json')
    common=Counter()
    for d in X.DRAFTS:
        key=lambda a:f'{d}:{a}'
        for base,new,preds in [('E1','E2',first),('E0','E2',first),('E1-L','E2',later),('E2','E3',later),('E1-L','E3',later)]:
            k=f'{d}:{base}->{new}'
            if preds:
                out['changes'][k]=pair_rows(preds,key(base),key(new))
            if key(base) in variants and key(new) in variants:
                diff=edits(variants,key(base),key(new))
                out['edits'][k]=diff
                if (base,new)==('E0','E2'):
                    common.update(diff['same_text_rules_added'])
        path=ROOT/'multi'/d.replace('/','_')/'edit_v2/extracted.json'
        if path.is_file():
            out['extraction'][d]=load(path)
    out['exact_repeated_new_E2_rules']={s:n for s,n in common.items() if n>1}
    for p in sorted((ROOT/'evolution').glob('round*/record.json')):
        row=load(p)
        out['rounds'].append({k:row[k] for k in ('round','active_supplement','scores','reasons','selected','diffs')}
                             | {'parent_chars':len(row['parent']),'selected_chars':len(row['selected_text'])})
    return out


def markdown(x):
    lines=['# Execution-Guided v2：配对统计与演化记录','',
           '仅使用已落盘的完整阶段；未完成不当作零收益。区间条件于固定技能、题单和采样。规则差异与题目变化是归因线索，不是规则级因果证据。','']
    def compact(r):
        ci=r['ci95_pp']; return f"{r['delta_pp']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]"
    if x['P0']:
        lines+=['## 固定技能跨题复验','', '| 比较 | 对照 PASS | E2 PASS | 救回/回退 | pp [题级 CI] | 分槽净 |', '|---|---:|---:|---:|---|---|']
        for a,p in x['P0']['E2_minus'].items():
            lines.append(f"| E2−{a} | {p['base_pass']}/{p['n_slots']} | {p['candidate_pass']}/{p['n_slots']} | {p['rescue']}/{p['regress']} | {compact(p)} | {p['net_by_rep']} |")
    for phase in ('multi','structured'):
        if x[phase]:
            lines+=['',f'## {phase}','', '| 比较 | 等权平均 pp [共用题级 CI] | 正/零/负初稿 | 各稿净槽 |','|---|---|---|---|']
            for a,p in x[phase].items():
                if 'mean_pp' in p:
                    lines.append(f"| {a} | {p['mean_pp']:+.2f} [{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}] | {p['positive_drafts']}/{p['zero_drafts']}/{p['negative_drafts']} | {p['net_by_draft']} |")
    for title,rows in x['changes'].items():
        if title.endswith('E1->E2') or title.endswith('E2->E3'):
            lines+=['',f'**{title}**：'+ ', '.join(f"#{r['qid']}/槽{r['rep']+1} {r['from_hard']}→{r['to_hard']}" for r in rows)]
    if x['evolution_entry']:
        lines+=['','## 十轮触发','',f"`{x['evolution_entry']}`"]
    for r in x['rounds']:
        lines.append(f"- 轮 {r['round']}：选 {r['selected']}，补充={r['active_supplement']}，技能字符 {r['parent_chars']}→{r['selected_chars']}，原因 {r['reasons']}。")
    if x['evolution']:
        lines+=['',f"独立确认：`{x['evolution']['confirmation']}`；演化−SkillOpt：`{x['evolution']['evolved_minus_SkillOpt']}`。"]
    live=[r for r in x['cost'] if r['status']=='receipt' and r['source']=='live']
    reused=[r for r in x['cost'] if r['status']=='receipt' and r['source']=='archive']
    lines+=['','## 账本','',f"新增 {sum(r['n'] for r in live)} 条回执，{sum(r['tokens'] for r in live):,} tokens；复用 {sum(r['n'] for r in reused)} 个槽（不计入新增），infra {sum(r['infra'] for r in live)}，截断 {sum(r['length'] for r in live)}，未决预留 {sum(r['n'] for r in x['cost'] if r['status']=='reserved')}。"]
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    data=build()
    X.M.arm_folder(ROOT/'analysis')
    from skill_local_night import dump
    dump(ROOT/'analysis/report.json',data)
    p=ROOT/'analysis/REPORT.md'; p.write_text(markdown(data))
    print(p)
