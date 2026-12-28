#!/usr/bin/env python3
"""Flash-only adapter for the accepted nonempty Train protocol; GLM files stay unchanged."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time
from urllib import error, request

import diag_flash_native_thinking as SSE
import resume_skill_nonempty_night as Resume
import skill_nonempty_night as Q
from skill_adaptive_slots import Slots

ROOT=Q.ROOT/'outputs/skill_nonempty_flash_20261223_adaptive'
ROUTE='https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1'
MODEL='deepseek_v4'
LABEL='deepseek-v4-flash'
CREDS=Q.ROOT/'configs/models_aimp_flash_newgw.local.yaml'


def build(role,messages):
    if any(set(m)!= {'role','content'} or m['role'] not in ('system','user','assistant') or not isinstance(m['content'],str) for m in messages):
        raise Q.R.StopRun('unexpected Flash tools or message type')
    return {'route':ROUTE,'role':role,'body':{'model':MODEL,'temperature':0.0,'max_tokens':Q.Q.CAPS[role],
                                             'stream':True,'reasoning_effort':'none','messages':messages}}


def receipt(raw):
    meta,channels=SSE.parse(raw,True)
    # Check every explicit model field, not only the last one; no alias fallback.
    models=set()
    for data in SSE.sse_data(raw):
        if data=='[DONE]':break
        try: obj=json.loads(data)
        except ValueError:continue  # parse_errors checked below
        if isinstance(obj,dict) and obj.get('model'):models.add(obj['model'])
    if models!={MODEL}:return {'infra':'response_identity'}
    usage=meta.get('usage')
    extras=(usage or {}).get('completion_tokens_details') or {}
    if any(channels[k] for k in ('reasoning','reasoning_content','reasoning_text')) or (usage or {}).get('reasoning_tokens',0) or extras.get('reasoning_tokens',0):
        return {'infra':'response_identity','detail':'Flash returned independent reasoning in OFF mode'}
    if not meta['done'] or meta['parse_errors'] or meta['finish_reason'] not in ('stop','length'):
        return {'infra':'response_identity','detail':'Flash invalid or incomplete SSE'}
    return {'model':MODEL,'content':channels['content'],'finish_reason':meta['finish_reason'],'usage':usage,
            'gateway_response_id':meta['response_id'],'reasoning_content':'','sse_done':True}


class Ledger(Q.Ledger):
    def call(self,key,role,messages):
        req=build(role,messages); encoded=Q.R.canonical(req); n=len(encoded.encode())
        if n>Q.MAX_BYTES[role]:self.fatal.set();raise Q.R.StopRun(f'Flash payload size exceeded: {role}')
        with self.gate:
            with self.lock,self.open() as j:
                db=j.db; old=db.execute('select request,response,status from calls where id=?',(key,)).fetchone()
                if old:
                    if old[0]!=encoded:raise Q.R.StopRun('Flash request identity drift')
                    if old[2]!='receipt':raise Q.R.StopRun('ambiguous Flash reservation; not resent')
                    rr=json.loads(old[1]); self.fatal.set() if rr.get('infra') else None
                    return rr
                if self.fatal.is_set():raise Q.R.StopRun('Flash ledger stopped after infra or cap')
                reserve=n+1000+req['body']['max_tokens']
                if j.spent>=self.cfg['max_attempts'] or reserve+db.execute('select coalesce(sum(reserved_tokens),0) from calls').fetchone()[0]>self.cfg['max_reserved_tokens']:
                    self.fatal.set();raise Q.R.StopRun('common Flash budget cap reached')
                db.execute('insert into calls values (?,?,null,?,?)',(key,encoded,'reserved',reserve))
            rr=self.transport(key,req)
            if rr.get('infra'):self.fatal.set()
            with self.lock,self.open() as j:
                j.db.execute("update calls set response=?,status='receipt' where id=?",(Q.R.canonical(rr),key))
            return rr


def provider():
    p=Q.Q.H.H.yaml.safe_load(CREDS.read_text())['providers'][LABEL]
    if (p.get('base_url','').rstrip('/'),p.get('model'))!=(ROUTE,LABEL) or not p.get('api_key'):
        raise Q.R.StopRun('Flash dedicated provider mismatch')
    return p


def make_transport(p):
    headers={'Content-Type':'application/json','Authorization':'Bearer '+p['api_key']}
    if p.get('aigc_user'):headers['AIGC-USER']=p['aigc_user']
    opener=request.build_opener(SSE.NoRedirect())
    def send(key,req):
        if req['route']!=ROUTE or req['body']!=build(req['role'],req['body']['messages'])['body']:
            raise Q.R.StopRun('unexpected Flash route or body')
        start=time.monotonic()
        try:
            with opener.open(request.Request(ROUTE+'/chat/completions',data=json.dumps(req['body'],ensure_ascii=False).encode(),headers=headers,method='POST'),timeout=150) as res:
                if 'text/event-stream' not in (res.headers.get('Content-Type') or '').lower():
                    return {'infra':'response_identity','detail':'Flash expected SSE'}
                raw=res.read(8_000_001)
            if len(raw)>8_000_000:return {'infra':'response_identity','detail':'Flash SSE size limit'}
            rr=receipt(raw)
        except error.HTTPError as ex:rr={'infra':f'HTTP {ex.code}'}; ex.close()
        except (OSError,UnicodeError):rr={'infra':'transport'}
        rr['_latency_s']=round(time.monotonic()-start,2);return rr
    return send


@contextmanager
def flash_paths():
    original_ledger,original_native=Q.Ledger,Q.N.config
    def config(*args,**kwargs):
        return {**original_native(*args,**kwargs),'target_model':MODEL,'optimizer_model':MODEL}
    Q.Ledger=Ledger; Q.N.config=config
    try:yield
    finally:Q.Ledger=original_ledger;Q.N.config=original_native


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--execute',action='store_true')
    cli.add_argument('--workers',type=int,choices=range(1,9),default=8)
    a=cli.parse_args(); ROOT.mkdir(mode=0o700,exist_ok=True)
    with Q.R.locked(ROOT/'supervisor'):
        e,g,m=Resume.bind_protocol(); p=provider()
        ref=Q.ROOT/'outputs/flash_protocol_20261215/D/response.sse'
        old=receipt(ref.read_bytes())
        if old.get('infra') or old['finish_reason']!='stop' or not old['content']:raise Q.R.StopRun('archived OFF fixture failed')
        for role in ('solver','editor'):
            req=build(role,[{'role':'user','content':'synthetic local contract check'}]); assert req['body']['max_tokens']==Q.Q.CAPS[role]
        manifest={'model':LABEL,'wire_model':MODEL,'route':ROUTE,'canonical_body':build('solver',[])['body'],
                   'editor_cap':Q.Q.CAPS['editor'],'frozen_train_protocol':Resume.MANIFEST,'groups':[x['id'] for x in m['groups']],
                   'pins':{str(f):Q.pin(f) for f in (Path(__file__),Path(Resume.__file__),Path(SSE.__file__),Path(__file__).with_name('skill_adaptive_slots.py'),ref)},
                   'no_new_dispatch_last_minutes':30,'phase_caps':{k:list(v) for k,v in Q.CAPS.items()}}
        Q.S.freeze(ROOT/'manifest.json',manifest)
        state=Q.State(ROOT,Q.old_status,ROOT/'FLASH_NIGHT_REPORT.md')
        state.beat(model=LABEL,route=ROUTE,manifest=str(ROOT/'manifest.json'),T0=None,handoff=None)
        if not a.execute:
            state.event(status='prepared_no_network',reason='Flash route/OFF and archived SSE verified');return
        wf=ROOT/'window.json'
        if wf.exists():w=Q.S.load(wf)
        else:
            t=time.time();w={'start':t,'deadline':t+43200,'cutoff':t+41400,'workers':a.workers,'scheduling':'per-model adaptive'};Q.S.freeze(wf,w)
        if w['workers']!=a.workers:raise Q.R.StopRun('Flash resume worker configuration drift')
        Q.T0=w['start'];Q.DEADLINE=w['deadline'];Q.CUTOFF=w['cutoff'];Q.STAMP='flash-'+Q.stamp(Q.T0).replace(':','')
        Q.S.freeze(ROOT/'native_imports.json',Q.live_import()); gate=Slots(a.workers)
        sent=gate.wrap(make_transport(p)); stopped=threading.Event()
        stop_reason=threading.Event()
        def checked_send(key,req):
            if stop_reason.is_set():return {'infra':'response_identity','detail':'previous Flash authorization or protocol failure'}
            rr=sent(key,req)
            if rr.get('infra') in ('response_identity','HTTP 401','HTTP 403','HTTP 429'):
                stop_reason.set();rr['detail']=rr.get('detail') or rr['infra'];rr['infra']='response_identity'
            return rr
        def periodic():
            while not stopped.wait(60):
                if time.time()>=Q.DEADLINE and not (ROOT/'handoff.json').is_file():
                    state.beat(crosses_handoff=True);Q.S.freeze(ROOT/'handoff.json',state.data.copy());state.render()
                elif int(time.time()-Q.T0)%600<60:state.beat()
        beat=threading.Thread(target=periodic,daemon=True);beat.start()
        state.event(status='ready',reason='Flash pinned and capacity recorded',T0=Q.stamp(Q.T0),handoff=Q.stamp(Q.DEADLINE),workers=a.workers)
        try:
            with flash_paths():Q.dispatch(e,g,m,checked_send,gate,state,ROOT)
        except Exception as ex:
            state.event(status='blocked',reason=f'{type(ex).__name__}: {ex}'); state.render();raise
        finally:
            stopped.set();beat.join()


if __name__=='__main__':main()
