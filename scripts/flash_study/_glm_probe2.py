#!/usr/bin/env python3 -I
"""GLM run_one 逐步探针: 每步写日志到 stderr+文件, 定位挂起点."""
import os, sys, time, traceback

LOG = open("/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/glm_smoke_20261228/probe.log", "w")
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n"); LOG.flush()

try:
    log("step0 start")
    os.environ['TF_CAPTURE_REASONING']='1'
    os.environ['TF_RUN_ONE_MAX_TOKENS']='32768'
    os.environ['TF_RUN_ONE_TIMEOUT']='90'
    os.environ['QWEN_CHAT_ENABLE_THINKING']='false'
    import importlib.util
    spec = importlib.util.spec_from_file_location('ydumper', '/data/zhuldz/lunwen/scripts/flash_study/_yaml_lite.py')
    ym = importlib.util.module_from_spec(spec); spec.loader.exec_module(ym)
    cfg = ym.load_provider('/data/zhuldz/lunwen/configs/models_aimp.local.yaml', 'glm-5.2')
    os.environ['QWEN_CHAT_API_KEY']=cfg['api_key']
    os.environ['QWEN_CHAT_BASE_URL']=cfg['base_url']
    os.environ['QWEN_CHAT_MODEL']=cfg['model']
    os.environ['QWEN_CHAT_API']=cfg['api']
    log(f"step1 cfg ok model={cfg['model']} base={cfg['base_url']}")

    sys.path.insert(0, '/data/zhuldz/skillopt')
    from skillopt.model import qwen_backend
    qwen_backend.TARGET_CONFIG.max_tokens=32768
    qwen_backend.TARGET_CONFIG.use_max_completion_tokens=True
    log("step2 qwen_backend ok")

    sys.path.insert(0, '/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib')
    from tf_global_v2_math import load_split, run_one, EVAL_TEMP
    import tf_global_v2_math as m
    m.set_temp(m.EVAL_TEMP)
    log(f"step3 tf_global_v2_math ok EVAL_TEMP={m.EVAL_TEMP}")

    SPLIT='/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
    log("step4 calling load_split ...")
    train=load_split(SPLIT,'train',shuffle_seed=0)
    log(f"step5 load_split ok n={len(train)}")
    item=train[0]
    log(f"step6 item id={item['id']} keys={list(item.keys())}")

    skill=open('/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md').read().strip()
    log(f"step7 skill loaded len={len(skill)}")

    # 先直接测 chat_target_message (run_one 内部用的)
    from skillopt.model import qwen_backend as _qb
    sys.path.insert(0, '/data/zhuldz/lunwen/scripts/flash_study')
    # _build_system / _build_user from math
    sys_m = m._build_system(skill) if hasattr(m, '_build_system') else None
    log(f"step8 has _build_system={hasattr(m,'_build_system')}")
    from tf_global_v2_math import _build_system, _build_user
    system = _build_system(skill); user = _build_user(item)
    log(f"step9 system len={len(system)} user len={len(user)}")

    log("step10 calling chat_target_message (single, max_tokens=2048 for speed) ...")
    t0=time.time()
    _msg, _usg = _qb.chat_target_message(system=system, user=user,
                                          max_completion_tokens=2048, retries=1,
                                          stage='glm_probe', timeout=90)
    log(f"step11 chat_target_message DONE dt={round(time.time()-t0,1)}s")
    log(f"  content[:200]={(_msg.content or '')[:200]!r}")
    log(f"  usage={_usg}")
    _meta = dict(getattr(_msg, 'metadata', {}) or {})
    _ch0 = _meta.get('choice0') or {}
    _rm = _ch0.get('message') or {}
    log(f"  finish_reason={_meta.get('finish_reason')} reasoning_content_len={len(str(_rm.get('reasoning_content') or ''))}")
    LOG.close()
except Exception as e:
    log(f"EXCEPTION: {e!r}")
    log(traceback.format_exc()[:1500])
    LOG.close()
