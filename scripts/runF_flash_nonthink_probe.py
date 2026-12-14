#!/usr/bin/env python3
"""Flash V4.1 非-thinking 流式对照 (2026-12-10). 判定"题目难 vs thinking 失控"。
单题, stream + thinking=False, 记录 finish/content/reasoning/ct/耗时/em。"""
import os, sys, time, json, yaml
ROOT = "/data/zhuldz/lunwen"
key = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml"))["providers"]["glm-5.2"]["api_key"]
os.environ.update({
    "TARGET_BACKEND": "qwen_chat", "QWEN_CHAT_API_KEY": key,
    "QWEN_CHAT_BASE_URL": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1",
    "QWEN_CHAT_MODEL": "volcengine-deepseek-v4.1-flash", "QWEN_CHAT_AIGC_USER": "zhuldz",
    "QWEN_CHAT_ENABLE_THINKING": "false", "QWEN_CHAT_MAX_TOKENS": "16384",
    "QWEN_CHAT_TIMEOUT_SECONDS": "1800", "QWEN_CHAT_TEMPERATURE": "0.0",
})
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, f"{ROOT}/scripts")
from skillopt.model import qwen_backend as qb
import qwen_stream_patch; qwen_stream_patch.install(qb, enabled=True)
_base = qb._post_chat_completion
def _fix(p, t, c):
    p = dict(p); p["stream"] = True; p.pop("chat_template_kwargs", None); return _base(p, t, c)
qb._post_chat_completion = _fix
import tf_global_v2_math as m
val = {str(i["id"]): i for i in m.load_split(
    "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42",
    "val", shuffle_seed=0)}
s0 = open("/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md").read()
out = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/outputs/xmodel/_probe/nonthinking_stream.jsonl"
for qid in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["202512:25", "202602:10"]):
    it = val[qid]; t = time.time()
    rec = {"qid": qid}
    try:
        msg, usg = qb.chat_target_message(system=m._build_system(s0), user=m._build_user(it),
                                          max_completion_tokens=16384, retries=1, timeout=1800)
        ev = m.math_evaluate(msg.content, it["correct_choice"], it["choices"])
        md = dict(getattr(msg, "metadata", {}) or {}); c0 = md.get("choice0") or {}; rm = c0.get("message") or {}
        rec.update(elapsed=round(time.time() - t), em=ev["em"], pred=ev.get("predicted_label"),
                   finish=md.get("finish_reason"), ct=usg.get("completion_tokens"),
                   content_len=len(msg.content), reason_len=len(rm.get("reasoning_content") or ""))
    except Exception as e:
        rec.update(elapsed=round(time.time() - t), err=str(e)[:160])
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(out, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
