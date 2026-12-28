#!/usr/bin/env python3 -I
"""GLM-5.2 独立三臂工程冒烟 v2 — 修正 v1 的三个问题.

v1 失败根因 (probe.log 诊断):
  1. GLM thinking OFF + 长 LiveMathBench prompt → 输出全进 reasoning_content, content="" → 0 分。
  2. 32K max_tokens + GLM 慢生成 (2048 token/70s) → 单题超 10 分钟 → timeout 600 杀死。
  3. venv yaml 污染 (lunwen/bin/activate) — 已用 _yaml_lite 绕过。

v2 修正:
  - 安装 glm_backend_patch (content<-reasoning_content 回填)。
  - 冒烟用 max_tokens=4096 (验证解析正确性, 非终评预算)。
  - 每题 k=1 (3 题 = 3 调用, 而非 9), ≤30 调用预算内。
  - 流式日志写文件 + stdout 无缓冲。
  - 单题超时 90s, 总超时 400s。

合法 Train18 前 3 题 (不碰 Test106/Val53)。独立冒烟账本。
验证: 模型身份 / thinking OFF / 解析回填 / usage / finish_reason / 判分 / 吞吐。
"""
import os, sys, time, json, hashlib, traceback

LOG_DIR = "/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/glm_smoke_20261228"
os.makedirs(LOG_DIR, exist_ok=True)
LOG = open(f"{LOG_DIR}/smoke_v2.log", "w")

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n"); LOG.flush()

try:
    log("=== GLM smoke v2 启动 ===")
    os.environ['TF_CAPTURE_REASONING'] = '1'
    os.environ['TF_RUN_ONE_MAX_TOKENS'] = '4096'   # 冒烟用小预算加速
    os.environ['TF_RUN_ONE_TIMEOUT'] = '90'
    os.environ['QWEN_CHAT_ENABLE_THINKING'] = 'false'  # GLM thinking OFF

    # yaml (绕过 venv 污染)
    import importlib.util
    spec = importlib.util.spec_from_file_location('ydumper', '/data/zhuldz/lunwen/scripts/flash_study/_yaml_lite.py')
    ym = importlib.util.module_from_spec(spec); spec.loader.exec_module(ym)
    cfg = ym.load_provider('/data/zhuldz/lunwen/configs/models_aimp.local.yaml', 'glm-5.2')
    os.environ['QWEN_CHAT_API_KEY'] = cfg['api_key']
    os.environ['QWEN_CHAT_BASE_URL'] = cfg['base_url']
    os.environ['QWEN_CHAT_MODEL'] = cfg['model']
    os.environ['QWEN_CHAT_API'] = cfg['api']
    log(f"cfg: model={cfg['model']} base={cfg['base_url']} api={cfg['api']}")

    sys.path.insert(0, '/data/zhuldz/skillopt')
    from skillopt.model import qwen_backend
    qwen_backend.TARGET_CONFIG.max_tokens = 4096
    qwen_backend.TARGET_CONFIG.use_max_completion_tokens = True

    # ★ 安装 GLM 解析补丁 (content<-reasoning_content 回填)
    sys.path.insert(0, '/data/zhuldz/lunwen/scripts/flash_study')
    import _backend_patch as glm_backend_patch
    glm_backend_patch.install_glm_parse_patch(qwen_backend)
    log("glm_backend_patch 已安装")

    sys.path.insert(0, '/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib')
    from tf_global_v2_math import load_split, run_one, EVAL_TEMP
    import tf_global_v2_math as m
    m.set_temp(m.EVAL_TEMP)
    log(f"EVAL_TEMP={m.EVAL_TEMP}")

    SPLIT = '/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
    train_items = load_split(SPLIT, 'train', shuffle_seed=0)
    log(f"load_split ok n={len(train_items)}")

    S0_SKILL = '/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md'
    skill = open(S0_SKILL, encoding='utf-8').read().strip()
    log(f"S0 skill len={len(skill)} sha8={hashlib.sha256(skill.encode()).hexdigest()[:8]}")

    smoke_items = train_items[:3]
    log(f"冒烟题: {[str(i['id']) for i in smoke_items]} (Train18 合法, 不碰 Test106)")
    log(f"冒烟预算: 30 调用, 实际: 3 题 × k=1 = 3 调用")
    log("=" * 70)

    ledger = {"start": time.time(), "calls": [], "n_calls": 0, "budget": 30, "max_tokens_smoke": 4096}

    consecutive_fail = 0
    for item in smoke_items:
        qid = str(item['id'])
        gold = str((item.get('correct_choice') or {}).get('label', ''))
        log(f"\n题 {qid} (gold={gold})")
        t0 = time.time()
        try:
            result = run_one(item, skill, stage='glm_smoke_v2', k=1)
            dt = time.time() - t0
            ledger['n_calls'] += 1
            pred = result.get('predicted_label', '?')
            em = result.get('em') if 'em' in result else None
            # run_one 返回 pass_rate/n_pass, em 不在顶层; 用 pass_rate>0 推断
            pr = result.get('pass_rate', -3)
            n_pass = result.get('n_pass', 0)
            n_err = result.get('n_error', 0)
            finish = result.get('finish_reason')
            trunc = result.get('truncated')
            n_ct = result.get('n_completion_tokens')
            n_rc = result.get('n_reason_chars')
            resp_len = len(result.get('response', '') or '')
            rec = {"qid": qid, "dt_s": round(dt,1), "pred": pred, "gold": gold,
                   "pass_rate": pr, "n_pass": n_pass, "n_error": n_err,
                   "finish_reason": finish, "truncated": trunc,
                   "completion_tokens": n_ct, "reason_chars": n_rc,
                   "response_len": resp_len}
            ledger['calls'].append(rec)
            ok = (n_err == 0)
            log(f"  {'OK' if ok else 'INFRA'} dt={dt:.1f}s pred={pred!r} gold={gold!r} "
                f"n_pass={n_pass} finish={finish} trunc={trunc} ct={n_ct} reason_chars={n_rc} resp_len={resp_len}")
            if not ok:
                consecutive_fail += 1
                log(f"  fail_reason: {result.get('fail_reason','')}")
                if consecutive_fail >= 3:
                    log("⚠️ 连续3次infra_fail, 暂停"); break
            else:
                consecutive_fail = 0
        except Exception as e:
            ledger['n_calls'] += 1
            dt = time.time() - t0
            err = traceback.format_exc()[:400]
            ledger['calls'].append({"qid": qid, "dt_s": round(dt,1), "exception": str(e)[:200], "traceback": err})
            log(f"  EXC dt={dt:.1f}s {e}")
            log(f"  {err}")
            consecutive_fail += 1
            if consecutive_fail >= 3:
                log("⚠️ 连续3次异常, 暂停"); break

    ledger['end'] = time.time()
    ledger['wall_s'] = round(ledger['end'] - ledger['start'], 1)

    log("\n" + "=" * 70)
    log("=== GLM smoke v2 汇总 ===")
    log(f"总调用: {ledger['n_calls']}/{ledger['budget']}")
    ok_calls = [c for c in ledger['calls'] if 'exception' not in c and c.get('n_error',0)==0]
    fail_calls = [c for c in ledger['calls'] if 'exception' in c or c.get('n_error',0)>0]
    log(f"成功(无infra): {len(ok_calls)}, infra/异常: {len(fail_calls)}")
    log(f"wall: {ledger['wall_s']}s")
    # thinking OFF 验证
    rcs = [c.get('reason_chars') for c in ok_calls if c.get('reason_chars') is not None]
    log(f"reason_chars (GLM thinking OFF 应为 0 或输出误路由): {rcs}")
    cts = [c.get('completion_tokens') for c in ok_calls if c.get('completion_tokens')]
    log(f"completion_tokens: {cts}")
    frs = {}
    for c in ledger['calls']:
        fr = c.get('finish_reason', '?')
        frs[fr] = frs.get(fr, 0) + 1
    log(f"finish_reason 分布: {frs}")
    # 判分验证
    preds = [(c.get('pred'), c.get('gold')) for c in ok_calls]
    log(f"pred vs gold: {preds}")
    # 吞吐
    dts = [c.get('dt_s') for c in ok_calls if c.get('dt_s')]
    if dts:
        log(f"单题耗时: {dts}, 均值={round(sum(dts)/len(dts),1)}s")

    with open(f"{LOG_DIR}/glm_smoke_v2_ledger.json", "w") as f:
        json.dump(ledger, f, indent=2, ensure_ascii=False)
    log(f"账本已存: {LOG_DIR}/glm_smoke_v2_ledger.json")
    LOG.close()
except Exception as e:
    log(f"FATAL: {e!r}")
    log(traceback.format_exc()[:1500])
    LOG.close()
