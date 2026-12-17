"""Hand-checkable single-function fixtures. Execute only through replay.Eval/Jail."""
import itertools
import json
from replay import finish, strict_record

Q='def echo(x):\n    Return x as an integer.'
SPEC={'entry_kind':'standalone_function','entry_name':'echo'}


def make(word, *, missing_pair=False):
    code='def echo(x):\n    import sys, time\n'
    bodies={'P':'return x','F':'return x + 1','E':'raise ValueError("synthetic exception")',
            'T':'time.sleep(30); return x','D':'print("debug"); return x',
            'M':'sys.exit(0)','B':'return True'}
    for i, token in enumerate(word,1):
        code+=f'    if x == {i}: {bodies[token]}\n'
    datum=json.dumps({'stdin':[repr([i]) for i in range(1,len(word)+1)],
                      'stdout':[repr([i]) for i in range(1,len(word)+1-int(missing_pair))]})
    return code, datum


def run_fixtures(E):
    rows=[]
    cases=[('patterns_'+w,w,(int('F' not in w),)*3,False) for n in (1,2,3)
           for w in map(''.join,itertools.product('PF',repeat=n))]
    cases.extend([
        ('first_exception_then_correct','EP',(0,0,0),False),
        ('first_correct_then_exception','PE',(0,0,0),False),
        ('timeout_then_correct','TP',(0,0,0),False),
        ('pollution_with_correct_return','DPP',(0,1,1),False),
        ('pollution_does_not_fix_wrong_return','FDP',(0,0,0),False),
        ('missing_middle_process_result','PMP',(0,0,0),False),
        ('missing_late_process_result','PPM',(0,0,0),False),
        ('missing_expected_pair','PP',(1,1,0),True),
        ('bool_instead_of_integer','B',(0,1,0),False),
    ])
    for cid,w,want,miss in cases:
        code,tc=make(w,missing_pair=miss)
        d5=E.legacy('d5',code,tc,Q);v2=E.legacy('v2',code,tc,Q);ref=E.strict(code,tc,SPEC)
        got=(d5['hard'],v2['hard'],ref['hard'])
        assert got==want,(cid,got,want,d5,v2,ref)
        rows.append(dict(id=cid,pattern=w,expected=list(want),actual=list(got),d5=d5,v2=v2,contract=ref))
    assert finish(['pass','pass'],3)['hard']==0
    assert strict_record('',0)=='missing_result'
    assert strict_record('ROUND3_DRIVER_RESULT {"case": 1, "ok": true}',0)=='invalid_result'
    assert strict_record('ROUND3_DRIVER_RESULT {"case": 0, "ok": true}\n'*2,0)=='duplicate_result'
    return {'jail':E.jail.probe,'schema':'hard order: D5, v2, independent','n':len(rows),'fixtures':rows}
