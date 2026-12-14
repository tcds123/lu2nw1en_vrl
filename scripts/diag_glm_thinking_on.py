#!/usr/bin/env python3
"""GLM-5.2 Thinking ON 隔离诊断 (2026-12-14, 用户要求).
用集团规范参数 chat_template_kwargs.enable_thinking=True + 真实 LiveMath 开发题,
端到端核验: 请求配置 / 实际推理输出 / 最终答案 / 结束状态 / token 消耗 / 评分。
独立进程, 少量开发题, 不碰正式跑, 不发并行大请求。

用法: python scripts/diag_glm_thinking_on.py <out.jsonl> <id1,id2,...> [MODE=think|nothink]
"""
import os, sys, time, json, yaml

ROOT = "/data/zhuldz/lunwen"
prov = yaml.safe_load(open(f"{ROOT}/configs/models_aimp.local.yaml", encoding="utf-8"))["providers"]["glm-5.2"]
MODE = os.environ.get("MODE", "think").lower()
MAXT = int(os.environ.get("MAXT", "16384"))
BASE = "https://aimpapi.midea.com/t-aigc/aimp-glm/v1"

os.environ.update({
    "TARGET_BACKEND": "qwen_chat", "OPTIMIZER_BACKEND": "qwen_chat",
    "QWEN_CHAT_API_KEY": prov["api_key"],
    "QWEN_CHAT_BASE_URL": BASE,
    "QWEN_CHAT_MODEL": "glm-5.2",
    "QWEN_CHAT_AIGC_USER": "zhuldz",
    "QWEN_CHAT_ENABLE_THINKING": "true" if MODE == "think" else "false",
    "QWEN_CHAT_MAX_TOKENS": str(MAXT),
    "QWEN_CHAT_TIMEOUT_SECONDS": "1800",
    "QWEN_CHAT_TEMPERATURE": "0.0",
})
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, f"{ROOT}/scripts")
from skillopt.model import qwen_backend as qb
import qwen_stream_patch
qwen_stream_patch.install(qb, enabled=True)

# 集团规范: 流式分支不走内层 _post, 必须在 stream patch 之后最外层改写 payload 显式带 enable_thinking
_base = qb._post_chat_completion
_ENABLE = (MODE == "think")
def _fix(p, t, c):
    p = dict(p); p["stream"] = True
    p["chat_template_kwargs"] = {"enable_thinking": _ENABLE}
    return _base(p, t, c)
qb._post_chat_completion = _fix

from skillopt.envs.livemathematicianbench.rollout import _build_system, _build_user
from skillopt.envs.livemathematicianbench.evaluator import evaluate as math_evaluate
import tf_global_v2_math as m

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
val = {str(i["id"]): i for i in m.load_split(SPLIT, "val", shuffle_seed=0)}
s0 = open("/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md").read()
system = _build_system(s0)

out = sys.argv[1]
ids = sys.argv[2].split(",")
for qid in ids:
    it = val[qid]; t = time.time()
    rec = {"qid": qid, "mode": MODE, "maxt": MAXT, "enable_thinking": _ENABLE,
           "payload_ck": {"enable_thinking": _ENABLE}, "model": "glm-5.2"}
    try:
        msg, usg = qb.chat_target_message(system=system, user=_build_user(it),
                                          max_completion_tokens=int(MAXT), retries=1, timeout=1800)
        ev = math_evaluate(msg.content, it["correct_choice"], it["choices"])
        md = dict(getattr(msg, "metadata", {}) or {}); c0 = md.get("choice0") or {}; rm = c0.get("message") or {}
        rec.update(elapsed=round(time.time() - t),
                   finish=md.get("finish_reason"),
                   pt=usg.get("prompt_tokens"), ct=usg.get("completion_tokens"),
                   content_len=len(msg.content), content_head=msg.content[:300],
                   reason_len=len(rm.get("reasoning_content") or ""),
                   reason_head=(rm.get("reasoning_content") or "")[:300],
                   em=ev["em"], pred=ev.get("predicted_label"),
                   gold=it["correct_choice"]["label"], correct=bool(ev["em"]))
    except Exception as e:
        rec.update(elapsed=round(time.time() - t), err=str(e)[:300])
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(out, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
