import sys, json, importlib.util, urllib.request
ROOT="/data/zhuldz/lunwen"
spec=importlib.util.spec_from_file_location("tr", ROOT+"/scripts/rq3_run_eval_test_s0.py")
tr=importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
import yaml
prov=yaml.safe_load(open(ROOT+"/configs/models_aimp.local.yaml",encoding="utf-8"))["providers"]["deepseek-v4-pro"]
ev=tr._load_evolver()
skill=open(ROOT+"/outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/best_skill.md").read()
items={str(it["id"]):it for it in ev.load_split(ROOT+"/data/appsplus_seed42_boltonsplit","test",truncate=True)}
it=items[sys.argv[1]]
def go(sysmsg, usrmsg, tag, mt):
    payload={"model":prov["model"],"messages":sysmsg+[{"role":"user","content":usrmsg}],"max_tokens":mt,"stream":False,"temperature":0.0}
    req=urllib.request.Request(prov["base_url"].rstrip("/")+"/chat/completions",data=json.dumps(payload).encode(),
        headers={"Content-Type":"application/json","Authorization":"Bearer "+prov["api_key"]})
    try:
        d=json.load(urllib.request.urlopen(req,timeout=120))
        u=d.get("usage",{}); print(tag,"pt",u.get("prompt_tokens"),"ct",u.get("completion_tokens"))
    except Exception as e: print(tag,"ERR",repr(e)[:100])
go([{"role":"system","content":skill}], ev._build_user(it), "skill+user", 16384)
go([{"role":"system","content":"You are a helpful assistant."}], ev._build_user(it), "tiny+user", 16384)
go([], ev._build_user(it), "user-only", 16384)
