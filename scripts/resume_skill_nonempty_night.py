#!/usr/bin/env python3
"""Continue the accepted nonempty protocol with a new scheduling window only."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import skill_nonempty_night as Q
from skill_adaptive_slots import Slots

BASE=Q.OUT
ROOT=Q.ROOT/'outputs/skill_nonempty_night_20261223'
MANIFEST='ced2d74fddd3e26ffba65ad0d28514b6eb064ca07ef829ee9983cb503283a260'


def bind_protocol():
    f=BASE/'manifest.json'
    accepted=Q.S.load(BASE/'offline_acceptance.json')
    if Q.pin(f)!=MANIFEST or accepted['manifest_sha256']!=MANIFEST:
        raise Q.R.StopRun('accepted manifest identity mismatch')
    # Read-only manifest path: this branch verifies all local/native pins and every
    # frozen item, without scanning candidates, revisiting references or running tests.
    e,groups,m=Q.prepare()
    if len(groups)!=3 or any(sum(map(len,g.values()))!=100 for g in groups):
        raise Q.R.StopRun('frozen group sizes mismatch')
    s0=Q.checked_initial()
    for i,g in enumerate(groups,1):
        checks={a:Q.R.hashed(Q.R.canonical(Q.C.messages(g[k][0],s0)).encode()) for a,k in [('A','selection'),('B','train1'),('C','selection')]}
        if checks!=m['initial_prompt_checks'][f'G{i}']:raise Q.R.StopRun('first solver prompt identity mismatch')
    return e,groups,m


def local_clients():
    ps=subprocess.check_output(['ps','-eo','pid=,ppid=,stat=,args='],text=True)
    stage=[];pro=[];others=[]
    for line in ps.splitlines():
        parts=line.split(None,3)
        if len(parts)!=4:continue
        pid,ppid,stat,cmd=parts
        if int(pid)==os.getpid() or stat.startswith('Z'):continue
        if re.match(r'\S*python(?:[\d.]+)?\s',cmd):
            if re.search(r'-u scripts/stage5_test_eval\.py (a0|a1|s0|skillopt)$',cmd):stage.append(int(pid))
            elif any(x in cmd for x in ('scripts/skill_nonempty_night.py','scripts/resume_skill_nonempty_night.py','scripts/skill_e2e_compare.py','scripts/skill_overnight.py','scripts/stage5_live_run.py','scripts/stage5_appsplus_prod.py')):others.append(int(pid))
        if re.match(r'\S*bash\s+scripts/flash_study/launch_pro_skillopt\.sh(?:\s|$)',cmd):pro.append(int(pid))
    return {'stage5_sequential':stage,'stage5_max_calls':len(stage),'pro_launcher':pro,'other_known_clients':others}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    a=p.parse_args()
    ROOT.mkdir(mode=0o700,exist_ok=True)
    with Q.R.locked(ROOT/'supervisor'):
        e,groups,m=bind_protocol()
        base_link={'accepted_manifest':str(BASE/'manifest.json'),'accepted_sha256':MANIFEST,
                   'offline_acceptance':str(BASE/'offline_acceptance.json'),'scope':'only new schedule; protocol and all Train IDs inherited unchanged',
                   'window_hours':12,'no_new_tasks_last_minutes':30}
        Q.S.freeze(ROOT/'protocol_link.json',base_link)
        clients=local_clients()
        state=Q.State(ROOT,Q.old_status,ROOT/'NIGHT_REPORT.md')
        state.beat(T0=None,handoff=None,protocol_link=str(ROOT/'protocol_link.json'),local_client_bounds=clients)
        if not a.execute:
            state.event(status='prepared_no_network',reason='exact accepted pins and initial solver prompts verified; no offline tests rerun')
            return
        window=ROOT/'window.json'
        w=Q.S.load(window) if window.exists() else None
        if w and w['workers']!=a.workers:raise Q.R.StopRun('execution window parameters drift')
        if Q.old_status()['lock_holders'] or any(x.get('reserved') for x in Q.old_status()['ledger_counts'].values()):
            state.event(status='blocked_capacity',reason='old pilot lock or unresolved receipt');return
        if not w:
            now=time.time();w={'T0':now,'deadline':now+43200,'cutoff':now+41400,'workers':a.workers,
                              'scheduling':'per-model adaptive, scoped to frozen queue'}
            Q.S.freeze(window,w)
        Q.T0,Q.DEADLINE,Q.CUTOFF=w['T0'],w['deadline'],w['cutoff'];Q.STAMP=Q.stamp(Q.T0).replace(':','')
        if not any(ROOT.glob('G*/started.json')) and time.time()>=Q.CUTOFF:
            state.event(status='window_expired',reason='no new group after cutoff');return
        state.beat(T0=Q.stamp(Q.T0),handoff=Q.stamp(Q.DEADLINE),capacity=w)
        Q.S.freeze(ROOT/'native_imports.json',Q.live_import())
        gate=Slots(a.workers); original_transport=Q.Q.make_transport()
        def observe(key,req):
            try:return original_transport(key,req)
            except Q.Q.H.L.LiveHttpError as exc:return {'infra':f'HTTP {exc.status}'}
            except (Q.Q.H.L.LiveTransportError,OSError):return {'infra':'transport'}
        transport=gate.wrap(observe)
        seen=threading.Event();stop=threading.Event()
        def send(k,payload):
            if not seen.is_set():
                seen.set();state.event(status='dispatched',reason='first live request entering transport')
            return transport(k,payload)
        def heartbeat():
            last=0
            while not stop.wait(10 if not (ROOT/'first_receipt.json').exists() else 60):
                now=time.time(); p=ROOT/'G1/A/requests.sqlite'
                if p.exists() and not (ROOT/'first_receipt.json').exists():
                    import json,sqlite3
                    with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=2) as db:
                        r=db.execute("select id,request,response,reserved_tokens from calls where status='receipt' and id like 'selection_eval_baseline/%' and json_extract(response,'$.model')=? and json_extract(response,'$.finish_reason') in ('stop','length') order by rowid limit 1",(Q.Q.MODEL,)).fetchone()
                    if r:
                        payload=json.loads(r[1]); messages=tuple(z['content'] for z in payload['body']['messages'])
                        i=next(it for it in groups[0]['selection'] if r[0].endswith('/q'+it['id']))
                        if payload['route']==Q.Q.ROUTE and messages==Q.C.messages(i,Q.checked_initial()):
                            doc={'slot':r[0],'reserved_tokens':r[3],'loaded_initial_sha256':Q.HASH,'next_automatic':['G1/B','G1/C','G1/D1,D2','G2'],'verified_at':Q.stamp()}
                            Q.S.freeze(ROOT/'first_receipt.json',doc);state.event(first_receipt=doc,reason='first genuine receipt, exact S0 prompt and budget verified')
                if now>=Q.DEADLINE and not (ROOT/'handoff.json').exists():
                    state.beat(crosses_handoff=True);Q.S.freeze(ROOT/'handoff.json',state.data.copy());state.render()
                if now-last>=600:state.beat();last=now
        t=threading.Thread(target=heartbeat,daemon=True);t.start()
        try:Q.dispatch(e,groups,m,send,gate,state,ROOT)
        except Exception as exc:
            state.event(status='blocked',reason=f'{type(exc).__name__}: {exc}');state.render();raise
        finally:stop.set();t.join()


if __name__=='__main__':main()
