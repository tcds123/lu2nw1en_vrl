#!/usr/bin/env python3
"""Flash Thinking 根因研究 — 无 Skill 作答受控对照 (2026-12-14).
区分: 是 S0 skill 诱导过度推理, 还是模型本身对定理题就长?
- A: 无 skill + thinking 32K (少量题 × 1 次)
记录 finish/content/reasoning/ct/耗时/em。极少调用, 不干扰 GLM。
"""
import os, sys, time, json, yaml
ROOT = "/data/zhuldz/lunwen"
key = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml"))["providers"]["glm-5.2"]["api_key"]
MAXT = os.environ.get("MAXT", "32768")
os.environ.update({
    "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
    "QWEN_CHAT_API_KEY": key,
    "QWEN_CHAT_BASE_URL": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1",
    "QWEN_CHAT_MODEL": "volcengine-deepseek-v4.1-flash", "QWEN_CHAT_AIGC_USER": "zhuldz",
    "QWEN_CHAT_ENABLE_THINKING": "true", "QWEN_CHAT_MAX_TOKENS": MAXT,
    "QWEN_CHAT_TIMEOUT_SECONDS": "1800", "QWEN_CHAT_TEMPERATURE": "0.0",
})
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt"); sys.path.insert(0, f"{ROOT}/scripts")
from skillopt.model import qwen_backend as qb
import qwen_stream_patch; qwen_stream_patch.install(qb, enabled=True)
_base = qb._post_chat_completion
EFFORT = int(os.environ.get("EFFORT", "5"))
def _fix(p, t, c):
    p = dict(p); p["stream"] = True
    p["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": EFFORT}
    return _base(p, t, c)
qb._post_chat_completion = _fix
from skillopt.envs.livemathematicianbench.rollout import _build_system, _build_user
from skillopt.envs.livemathematicianbench.evaluator import evaluate as math_evaluate
import tf_global_v2_math as m

val = {str(i["id"]): i for i in m.load_split(
    "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42",
    "val", shuffle_seed=0)}
out = sys.argv[1]
mode = os.environ.get("MODE", "noskill")   # noskill | s0
s0 = open("/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md").read()
system = _build_system("" if mode == "noskill" else s0)
for qid in sys.argv[2].split(","):
    it = val[qid]; t = time.time()
    rec = {"qid": qid, "mode": mode, "maxt": MAXT, "effort": EFFORT}
    try:
        msg, usg = qb.chat_target_message(system=system, user=_build_user(it),
                                          max_completion_tokens=int(MAXT), retries=1, timeout=1800)
        ev = math_evaluate(msg.content, it["correct_choice"], it["choices"])
        md = dict(getattr(msg, "metadata", {}) or {}); c0 = md.get("choice0") or {}; rm = c0.get("message") or {}
        rec.update(elapsed=round(time.time() - t), em=ev["em"], pred=ev.get("predicted_label"),
                   corr=ev.get("predicted_label") and it["correct_choice"]["label"],
                   finish=md.get("finish_reason"), ct=usg.get("completion_tokens"),
                   content_len=len(msg.content), content_head=msg.content[:200],
                   reason_len=len(rm.get("reasoning_content") or ""))
    except Exception as e:
        rec.update(elapsed=round(time.time() - t), err=str(e)[:160])
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(out, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
