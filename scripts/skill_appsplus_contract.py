"""Complete-case APPS-Plus contract for native trainer, selection and development eval.

The execution/normalization engines are the existing Round 3 Eval and Stage 5 jail.
This module never loads a dataset split or makes a network call.
"""
from collections import Counter
import json
from types import FunctionType, MethodType

import skill_local_pilot as P

VERSION = 'appsplus-round3-full-cases-v1'
ROUTES = ('stdin', 'class_method', 'top_function')
AMBIGUOUS = {'ambiguous_list_route','class_sig_but_pipe_io','fncall_meta_with_formatted_io'}


class InvalidContract(ValueError):
    pass


def engine():
    m=P.load_module('appsplus_full_contract_engine',P.R3/'scripts/replay.py')
    e=m.Eval(P.ROOT,m.Jail(P.S.DEFAULT_JAIL))
    # Round 3's historical compatibility prelude supplies missing imports.
    # Turn it off only for this instance: candidate bytes go to the jail unchanged.
    f=m.Eval.strict
    e.strict=MethodType(FunctionType(f.__code__,dict(f.__globals__, HDR=''),f.__name__,f.__defaults__,f.__closure__),e)
    e.strict.__func__.__kwdefaults__=f.__kwdefaults__
    return e


def pairs(raw):
    try:
        obj=json.loads(raw)
        x,y=obj['stdin'],obj['stdout']
    except (ValueError,TypeError,KeyError) as e:
        raise InvalidContract('invalid_case_data') from e
    if not isinstance(x,list) or not isinstance(y,list) or not x or len(x)!=len(y):
        raise InvalidContract('missing_expected_pair')
    return x,y


def runtime(raw):
    # Raw dataset cells may be typed JSON lists. Round 3 consumes cell strings;
    # preserve all cells and order without the legacy truncator's sorting/zip.
    x,y=pairs(raw)
    return json.dumps({'stdin':[str(v) for v in x],'stdout':[str(v) for v in y]},ensure_ascii=False)


def prepare(E,item):
    """Resolve from task and cases only, not from the candidate source."""
    raw=runtime(item['test_code']); xs,_=pairs(raw)
    r=E.oracle.route(xs[0],item['question'],'')
    if set(r['tags']) & AMBIGUOUS and r['task_type']=='stdin':
        raise InvalidContract('ambiguous_route')
    spec=None
    if r['task_type']!='stdin':
        if r['task_type'] not in ('fncall_cls','fncall_def'):
            raise InvalidContract('unknown_route:'+r['task_type'])
        _,name,params=r['question_sig']
        if not name or not name.isidentifier(): raise InvalidContract('invalid_signature')
        spec={'entry_name':name,'entry_kind':'class_method' if r['task_type']=='fncall_cls' else 'top_function','params':params}
    return bind(item,spec)


def bind(item,spec):
    raw=runtime(item['test_code']); xs,_=pairs(raw)
    if spec and (spec['entry_kind'] not in ROUTES[1:] or not spec['entry_name'].isidentifier()):
        raise InvalidContract('invalid_signature')
    return {**item,'test_code':raw,'contract_spec':spec,'n_expected':len(xs),'runtime_sha256':P.R.hashed(raw.encode()),
            'source_case_sha256':P.R.hashed(item['test_code'].encode()),
            'task_type':spec['entry_kind'] if spec else 'stdin'}


def messages(item,skill):
    system=('You are an expert competitive programmer solving problems in Python. '
            'The explicit task interface in the user message overrides any generic skill advice. '
            'Output one complete Python code block. Use only the standard library; no file or network access.')
    if skill.strip(): system+='\n\n## Skill\n'+skill.strip()
    return system,item['question']+'\n\n'+P.contract_text(item['contract_spec'])


def grade(E,item,response):
    """A model error is a scored zero; an untrusted judge/transport is never a training zero."""
    n=item['n_expected']; raw=item['test_code']; spec=item['contract_spec']
    if len(pairs(raw)[0])!=n or P.R.hashed(raw.encode())!=item['runtime_sha256']:
        raise InvalidContract('frozen runtime drift')
    text=response.get('content')
    def result(h,status,dispatched,signal,code=''):
        soft=status.count('pass')/n if h is not None else None
        return {'id':str(item['id']),'question':item['question'],'task_type':item['task_type'],
                'hard':h,'soft':soft,'pass_rate':soft,'agent_ok':h is not None,
                'fail_reason': '' if h==1 else signal,'error_type':'' if h==1 else signal,
                'response':text if isinstance(text,str) else '', 'code':code,'finish_reason':response.get('finish_reason'),
                'case_status':status,'n_expected':n,'n_dispatched':dispatched,'contract':VERSION,'n_turns':1}
    if response.get('infra') or response.get('finish_reason') not in ('stop','length') or not isinstance(text,str):
        return result(None,['not_dispatched']*n,0,'infra_transport')
    code=E.native['extract_code'](text)
    try:
        v=E.strict(code,raw,spec) if spec else E.stdin(text,raw)
    except (OSError,RuntimeError):
        return result(None,['unverified']*n,None,'infra_jail',code)
    if v['short_circuit']=='empty_code' and v['n_expected']==n:
        return result(0,['empty_code']*n,0,'empty_code',code)
    if v['short_circuit'] or v['n_expected']!=n or v['n_dispatched']!=n or len(v['status'])!=n:
        return result(None,['unverified']*n,v['n_dispatched'],'infra_contract',code)
    status=v['status']; h=int(all(s=='pass' for s in status))
    return result(h,status,n,'pass' if h else next(s for s in status if s!='pass'),code)


def grade_native(E,item,response):
    r=grade(E,item,response)
    if not r['agent_ok']:
        raise P.R.StopRun(f"{r['contract']} {r['id']}: {r['error_type']}; do not feed infra to native optimizer")
    return r


def audit_rows(rows):
    return {'problems':len(rows),'hard_pass':sum(r['hard']==1 for r in rows),
            'case_status':dict(Counter(s for r in rows for s in r['case_status'])),
            'excluded_infra':sum(not r['agent_ok'] for r in rows)}
