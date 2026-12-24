"""Paired, stratified APPS-Plus reports. Reporting never controls dispatch."""
from collections import Counter
from pathlib import Path
import numpy as np

from skill_local_night import dump
import skill_e2e_compare as Q

S=Q.S
PAIRS=(('A','S0'),('B','S0'),('C','S0'),('C','A'),('B','A'))


def contrasts(rows,pairs,seed=20261222):
    by={}; routes={}; result={}
    for r in rows:
        q=r['batch'],r['id']; routes[q]=r['route']; k=r['repeat']
        for a in r['arms']:by.setdefault(q,{})[a,k]=r['hard']
    keys=list(by); batches=dict.fromkeys(b for b,_ in keys)
    for label in [*batches,'combined']:
        ks=[q for q in keys if label=='combined' or q[0]==label]
        arms=sorted({a for q in ks for a,k in by[q]})
        valid=[q for q in ks if all(by[q].get((a,k)) is not None for a in arms for k in (0,1))]
        rng=np.random.default_rng(seed); samples={}
        for b in batches:
            ii=np.array([i for i,q in enumerate(valid) if q[0]==b],dtype=int)
            if len(ii):samples[b]=ii[rng.integers(len(ii),size=(10000,len(ii)))]
        draw=np.concatenate(list(samples.values()),axis=1) if samples else None
        rd={'expected_questions':len(ks),'common_valid_questions':len(valid),
            'observed_by_arm':{a:sum(by[q].get((a,k)) is not None for q in ks for k in (0,1)) for a in arms},'contrasts':{}}
        for a,s in pairs:
            if draw is None or a not in arms or s not in arms:continue
            x,y=[np.array([[by[q][k,r] for r in (0,1)] for q in valid],dtype=int) for k in (a,s)]
            dx=x-y; f=np.array([routes[q]!='stdin' for q in valid]); res=dx==1; reg=dx==-1
            ci=np.quantile(dx.mean(1)[draw].mean(1)*100,[.025,.975]).tolist()
            rd['contrasts'][f'{a}-{s}']={'pp':float(dx.mean()*100),'ci95':ci,'slots':int(x.size),'passes':[int(x.sum()),int(y.sum())],
                'net_by_repeat':dx.sum(0).tolist(),'rescue':[int(res.sum()),int((y==0).sum())],
                'regression':[int(reg.sum()),int((y==1).sum())],
                'function_regression':[int(reg[f].sum()),int((y[f]==1).sum())], 'boot':(dx.mean(1)[draw].mean(1)*100).tolist()}
        result[label]=rd
    return result


def group_results(path):
    out={}
    for a in 'ABC':
        f=path/a/'finished.json'
        if not f.is_file():continue
        d=S.load(f); r=d['rounds']; name={'A':'selection_vs_s0','B':'selection','C':'selection'}[a]
        curve={}; score=0.; k=0; accepted=0
        for threshold in (56,112,168,224):
            while k<len(r) and r[k]['cumulative_budget']['calls']<=threshold:
                z=r[k];k+=1
                if z['accepted']:
                    sr=z.get(name); ds=sr['delta_pp'] if sr else (z.get('selection_hard',0)-z.get('baseline_hard',0))*100
                    score=score+ds if a=='B' else ds; accepted=z['round']
            curve[threshold]={'committed_through_round':k,'accepted_round':accepted,'selection_gain_pp':score,
                              'basis':'sum of consecutive parent comparisons' if a=='B' else 'fixed optimizer baseline'}
        out[a]={'profile':d['profile'],'budget':d['budget'],'elapsed_s':d['elapsed_s'],
                'legal':[sum(x['legal'] for x in r),len(r)],'accepts':[x['round'] for x in r if x['accepted']],
                'reasons':dict(Counter(x['reason'] for x in r)), 'curve':curve,'rounds':r}
    return out


def strip_boot(result):
    return {b:{**x,'contrasts':{k:{z:v for z,v in y.items() if z!='boot'} for k,y in x['contrasts'].items()}} for b,x in result.items()}


def render(root,old,state,report):
    rows=['# APPS-Plus 非空 S₀ 夜间实验报告','',f"队列状态：{state['status']}｜{state['updated']}",
          f"依赖/下一项：{state.get('next','—')}；阻塞/说明：{state.get('reason','—')}",'',
          'Train 开发评估，不是历来未见。未读取 Test，Val64 继续封存。区间条件于已生成技能，不代表跨训练稳定性。',
          '', '## 空初始化 pilot（仅探索）','', f"完成臂：{', '.join(old['finished'])}；账本状态：`{old['ledger_counts']}`。"]
    if old['summary_exists']:
        d=S.load(Q.OUT/'summary.json')['development']; rows+=['',f"旧独立开发：各臂通过次数 `{d['passes']}`。按原协议分开统计，不与非空结果混用。"]
    export={}; complete=[]; all_rounds=[]
    for folder in sorted(root.glob('G[123]')):
        g=folder.name; rows+=['',f'## {g} 非空端到端比较','', '| 臂 | 合法候选 / 轮次 | 接受轮 | 字符 | 调用 | 实耗 tokens | 预留 | length / infra | 墙钟秒 |','|---|---:|---|---:|---:|---:|---:|---:|---:|']
        arms=group_results(folder); d={'arms':arms}
        for a,v in arms.items():
            b=v['budget']; rows.append(f"| {a} | {v['legal'][0]}/{v['legal'][1]} | {v['accepts']} | {v['profile']['characters']} | {b['calls']} | {b['usage'].get('total_tokens','—')} | {b['reserved_tokens']} | {b['length']} / {b['infra']} | {v['elapsed_s']:.0f} |")
            all_rounds.extend({'group':g,'arm':a,**x} for x in v['rounds'])
        if arms:rows+=['', '选择预算点（56 / 112 / 168 / 224；只报选择，不与开发混用）：']+[f"- {a}: `"+' / '.join(f"{x['selection_gain_pp']:.2f}" for x in v['curve'].values())+f"` pp；原因 `{v['reasons']}`。" for a,v in arms.items()]
        for sub in ('development','diagnosis'):
            f=folder/sub/'finished.json'
            if not f.exists():continue
            data=S.load(f); table=data['rows']; a=sorted({a for x in table for a in x['arms']}); spec=None
            if sub=='diagnosis':
                spec=S.load(folder/sub/'plan.json');pairs=(('all_sources','S0'),('single_source','S0'),('all_sources','single_source')) if spec['kind']=='sources' else (('rejected','gate_reference'),('final','gate_reference'),('rejected','final'))
            else:pairs=PAIRS
            stat=contrasts(table,pairs);d[sub]={'rows':table,'stats':strip_boot(stat),'budget':data['budget']}
            if sub=='development' and data['complete'] and len(arms)==3:complete.append((g,stat['combined']['contrasts']))
            rows+=['',f"### {'H 诊断（不参与晋升）' if spec else '独立开发 D1 / D2'}",'',f"账本：`{data['budget']}`。完整：{data['complete']}。",
                   '| 批次 | 对比 | 净增 pp [95% CI] | 两重复净题数 | 救回/原错 | 回退/原对 | 函数回退/原对 | 共同有效题 |',
                   '|---|---|---:|---|---|---|---|---|']
            for batch,x in stat.items():
                for k,y in x['contrasts'].items():
                    lo,hi=y['ci95']; rat=lambda z:'/'.join(map(str,z))
                    rows.append(f"| {batch} | {k} | {y['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {y['net_by_repeat']} | {rat(y['rescue'])} | {rat(y['regression'])} | {rat(y['function_regression'])} | {x['common_valid_questions']}/{x['expected_questions']} |")
            if sub=='development':
                for a,v in arms.items():
                    sel=v['curve'][224]['selection_gain_pp']; new=stat['combined']['contrasts'].get(f'{a}-S0')
                    if new and v['accepts']:rows.append(f"- {a} 选择 − 开发净增差：{sel-new['pp']:+.2f} pp（B 为逐次父本差之和，非固定参照选择得分）。")
        export[g]=d
    rows+=['','## 完整组等权汇总','']
    if not complete:rows+=['无完整组，不作算法排名。']
    else:
        mean={}
        for key in complete[0][1]:
            parts=[x[key] for _,x in complete]; ds=[y['pp'] for y in parts]
            # Draw within each group independently; shift deterministic index streams across groups.
            boots=np.mean([np.roll(y['boot'],i*1471) for i,y in enumerate(parts)],axis=0)
            ci=np.quantile(boots,[.025,.975]).tolist()
            mean[key]={'equal_weight_pp':float(np.mean(ds)), 'per_group_pp':ds,'conditional_ci95':ci}
            rows.append(f"- {key}：{np.mean(ds):+.2f} pp；各组 {ds}；条件区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]。")
        export['complete_equal_weight']=mean
    rows+=['','## 交接','',f"- 已核对的状态、最近记录和下一项：`{root/'status.json'}`。",
           f"- 冻结清单：`{root/'manifest.json'}`。未决 reservation 只隔离，不自动重发。",
           '- 恢复命令（仅限原授权有效、确认无活实例及共享冲突）：`PYTHONPATH=/data/zhuldz/lunwen lunwen/bin/python -u scripts/skill_nonempty_night.py --execute`。',
           '- 改进优先项：若无成对 H 证据，不推广多来源合并；先用真实合并来源、合法候选和开发回退定位收益损失的环节。']
    dump(root/'night_tables.json',export);dump(root/'night_rounds.json',all_rounds)
    tmp=report.with_suffix('.tmp');tmp.write_text('\n'.join(rows)+'\n');tmp.replace(report)
