"""0 API. Exercise a reviewed, digest-pinned subset of the supplied Run F code with synthetic scores."""
import ast
import hashlib
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

def pinned(module, digest):
    raw = Path('code/runf_lib',module+'.py').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Source revision changed. Review the selected lines before using this test.')
    return raw.decode()

src=pinned('skill_evolver_math_f','5d4a4d5d83c703d288978adc7a510b99b786b768b2141cface7c62355d6dba93')
helper=pinned('skill_evolver_math','d2921b6e85ec48774ec8cb16699fd2b76cc916a22d584d6a3c194dc98cf79ce5')
stats=pinned('tf_global_v2_math','b7cba68bfd24606ce1526aac958134bf8916c667faa34cd4c34393e5639e6bfa')
env=dict(hashlib=hashlib,print=lambda *args,**kwargs:None)
for source,names in [(stats,{'md5','bootstrap_ci_lower'}),
                     (helper,{'build_report','_paired_diff_report','_report_passes','_hz','_node_evidence','_s0_sample_id'})]:
    for node in ast.parse(source).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(source,node),env)
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key=node.targets[0].id
            if key in {'MIN_VALID_QIDS','MIN_COVERAGE','COMPLETE','INCOMPLETE','MISSING','SCORE_PAIRED','PROTO_PAIRED'}:
                env[key]=ast.literal_eval(node.value)
def fragment(start,end):
    return textwrap.dedent('\n'.join(src.splitlines()[start-1:end]))

out={'gate':{},'split':{}}
for split,exclude in [(False,False),(False,True),(True,False),(True,True)]:
    ctx=dict(env,args=NS(probe_split=split,select_exclude_train=exclude,probe_seed=42,probe_ratio=0.5),
             select_items=list(range(71)),val_items=list(range(18,71)))
    exec(fragment(4658,4678),ctx)
    q,d=set(ctx['probe_items']),set(ctx['diag_items'])
    out['split'][f'split={split},exclude={exclude}']={'probe':len(q),'diag':len(d),'overlap':len(q&d),
                                                     'train_in_probe':len(q&set(range(18)))}
assert [v['probe'] for v in out['split'].values()]==[71,53,36,53]
assert list(out['split'].values())[2]['overlap']==0
assert list(out['split'].values())[3]['overlap']>0
out['same_qids_changed_scores_same_id']=env['_s0_sample_id']({'q':0})==env['_s0_sample_id']({'q':1})
# Run the actual candidate loop and the leaf/global selection block inside one dummy facet.
# Mock only external inputs, candidate/trace construction, model sampling and admission filter.
body='for one_facet in [0]:\n'+textwrap.indent(fragment(3298,3457),'    ')
for label,first,second,missing,admit,expected in [
    ('trace_positive_leaf_negative',1,-1,False,True,False),
    ('trace_negative_leaf_positive',-1,1,False,True,True),
    ('incomplete_leaf',1,1,True,True,False),
    ('complete_leaf',1,1,False,True,True),
    ('archive_rejected',1,1,False,False,True)]:
    qids=[str(i) for i in range(71)]
    trace=[]
    stages=[]
    def paired(items,cand,base,stage,**kwargs):
        stages.append(stage)
        leaf_eval=stage=='evolver_facet_paired_leaf'
        delta=(second if leaf_eval else first)/3
        seq=qids[1:] if leaf_eval and missing else qids
        return 2/3,delta,len(seq),{i:[delta] for i in seq},{i:2/3-delta for i in seq}
    leaf=NS(skill='old',facet_label='synthetic')
    ctx=dict(env,leaf=leaf,sampled_parent=leaf,ax='synthetic',t=1,best_skill='old',base_pass=0.5,
             args=NS(paired_rescore=True,eval_k=3,pool_filter=True,pool_eps=0),
             eval_paired=paired,probe_items=qids,_exp_qids=qids,EVAL_DEADLINE_S=None,
             cand_list=[({},0)],facet_compose=lambda *_:'new',title='t',
             _ArchiveNode=lambda skill,*a,**kw:NS(skill=skill,**kw),_inherit_active=False,_use_paired=True,
             _incumbent_locked_skill='old',_incumbent_locked_hash=env['md5']('old'),_s0_mean_pass=0.5,
             evald=[],new_active=[],gate_trace=NS(record=lambda **kw:trace.append(kw)),archive=[],
             iter_counts={'facet_edit':dict(evaluated=0,admitted=0,promoted=0)},_G_REPORTS={},n_par=1,
             no_improve=0,pool_gates={},_tally_pool_filter=lambda *a:None,admission_filter=lambda *a,**kw:(admit,'mock'))
    exec(body,ctx)
    report=ctx['_G_REPORTS'][env['md5']('new')]
    assert (ctx['new_active'][0].skill=='new')==expected
    assert (ctx['best_skill']=='new')==expected and bool(ctx['archive'])==admit
    assert stages==['evolver_facet_paired','evolver_facet_paired_leaf']
    out['gate'][label]=dict(stages=stages,logged_ci=trace[0]['val_ci'],leaf_ci=round(report['ci_lower'],6),
                            coverage=report['coverage'],status=report['evaluation_status'],
                            archived=bool(ctx['archive']),leaf=ctx['new_active'][0].skill,global_skill=ctx['best_skill'])
print(json.dumps(out,indent=2))
