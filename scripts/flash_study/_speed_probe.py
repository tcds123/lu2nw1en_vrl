#!/usr/bin/env python3 -I
"""GLM 速度诊断: AIME 短 prompt vs LiveMathBench 长 prompt, 不同超时.

目的: 定位 GLM socket timeout 根因, 确认 AIME 迁移 (短数值题) 是否可行.
"""
import os, sys, time, json, requests

LOG = open("/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/glm_smoke_20261228/speed_probe.log", "w")
def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True); LOG.write(line+"\n"); LOG.flush()

import importlib.util
spec = importlib.util.spec_from_file_location('ydumper', '/data/zhuldz/lunwen/scripts/flash_study/_yaml_lite.py')
ym = importlib.util.module_from_spec(spec); spec.loader.exec_module(ym)
cfg = ym.load_provider('/data/zhuldz/lunwen/configs/models_aimp.local.yaml', 'glm-5.2')
url = cfg['base_url'].rstrip('/') + '/chat/completions'
key = cfg['api_key']

def call(messages, max_tokens, timeout, label):
    t0 = time.time()
    try:
        r = requests.post(url, headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
            json={'model':cfg['model'],'messages':messages,'max_tokens':max_tokens,
                  'chat_template_kwargs':{'thinking':False}},
            timeout=timeout)
        dt = time.time()-t0
        d = r.json()
        ch = d['choices'][0]['message']
        c = ch.get('content') or ''
        rc = ch.get('reasoning_content') or ''
        log(f"[{label}] OK status={r.status_code} dt={dt:.1f}s content_len={len(c)} reasoning_len={len(rc)} finish={d['choices'][0].get('finish_reason')} ct={d.get('usage',{}).get('completion_tokens')}")
        log(f"  content_tail={repr(c[-120:])}")
        return True
    except Exception as e:
        dt = time.time()-t0
        log(f"[{label}] ERR dt={dt:.1f}s {type(e).__name__}: {str(e)[:150]}")
        return False

# Test 1: AIME 短数值题 (无 choices), max_tokens=4096, timeout=80
log("=== Test 1: AIME 短 prompt (数值题, 无 choices) ===")
aime0 = json.loads(open('/data/zhuldz/lunwen/data/aime25.jsonl').readline())
call([{'role':'user','content':'Solve this AIME problem step by step. Put the final integer answer in \\boxed{}.\n\n'+aime0['problem']}],
     4096, 80, "AIME-short-4096")

# Test 2: AIME 短题, max_tokens=8192, timeout=120
log("=== Test 2: AIME 短 prompt, max_tokens=8192, timeout=120 ===")
call([{'role':'user','content':'Solve this AIME problem step by step. Put the final integer answer in \\boxed{}.\n\n'+aime0['problem']}],
     8192, 120, "AIME-short-8192")

# Test 3: LiveMathBench 长 prompt (system+user), max_tokens=4096, timeout=180
log("=== Test 3: LiveMathBench 长 prompt, max_tokens=4096, timeout=180 ===")
sys.path.insert(0, '/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib')
sys.path.insert(0, '/data/zhuldz/skillopt')
from tf_global_v2_math import load_split, _build_system, _build_user
SPLIT='/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
train=load_split(SPLIT,'train',shuffle_seed=0)
skill=open('/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md').read().strip()
system=_build_system(skill); user=_build_user(train[0])
call([{'role':'system','content':system},{'role':'user','content':user}],
     4096, 180, "LMB-long-4096")

# Test 4: LiveMathBench 长 prompt, max_tokens=2048, timeout=120 (看是否 length 截断快返回)
log("=== Test 4: LiveMathBench 长 prompt, max_tokens=2048, timeout=120 ===")
call([{'role':'system','content':system},{'role':'user','content':user}],
     2048, 120, "LMB-long-2048")

# Test 5: LiveMathBench 长 prompt 用 stream=True (流式, 可能避免缓冲超时)
log("=== Test 5: LiveMathBench 长 prompt, stream=True, max_tokens=4096, timeout=180 ===")
t0=time.time()
try:
    r = requests.post(url, headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
        json={'model':cfg['model'],
              'messages':[{'role':'system','content':system},{'role':'user','content':user}],
              'max_tokens':4096,'stream':True,'stream_options':{'include_usage':True},
              'chat_template_kwargs':{'thinking':False}},
        timeout=180, stream=True)
    cp=[]; rp=[]; fr=None; usage={}
    for line in r.iter_lines():
        if not line: continue
        line=line.decode('utf-8','replace')
        if not line.startswith('data:'): continue
        data=line[5:].strip()
        if data=='[DONE]': break
        try: j=json.loads(data)
        except: continue
        if j.get('usage'): usage=j['usage']
        for ch in j.get('choices') or []:
            fr=ch.get('finish_reason') or fr
            d=ch.get('delta') or {}
            if d.get('content'): cp.append(d['content'])
            if d.get('reasoning_content'): rp.append(d['reasoning_content'])
    dt=time.time()-t0
    c=''.join(cp); rc=''.join(rp)
    log(f"[LMB-stream-4096] OK dt={dt:.1f}s content_len={len(c)} reasoning_len={len(rc)} finish={fr} ct={usage.get('completion_tokens')}")
    log(f"  content_tail={repr(c[-120:])}")
except Exception as e:
    dt=time.time()-t0
    log(f"[LMB-stream-4096] ERR dt={dt:.1f}s {type(e).__name__}: {str(e)[:150]}")

log("=== 速度诊断完成 ===")
LOG.close()
