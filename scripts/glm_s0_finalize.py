#!/usr/bin/env python3
"""#27 收尾: 从 GLM train_s0_cache.json 重算 s0_summary.json (0 API).

只做汇总与断言, 不改 cache。
- 有效通过 = agent_ok is True and hard == 1
- 有效失败 = agent_ok is True and hard == 0
- 基础设施失败 = 其余 (agent_ok 非 True: 超时/网关错误等)
断言 有效通过 + 有效失败 + 基础设施失败 == 80。
s0_summary.json 被单题 --only-ids 追加运行覆盖过 (train_n=1), 本脚本以 cache 的重算子集重建,
旧的 walk_trace 字段无法从 cache 复原, 明确记为不可用而不是伪造。
"""
import json
import os

OUT = "outputs/rq3/glm-5.2"
CACHE = os.path.join(OUT, "train_s0_cache.json")
SUMMARY = os.path.join(OUT, "s0_summary.json")

cache = json.load(open(CACHE, encoding="utf-8"))
valid_pass, valid_fail, infra = [], [], []
for qid, r in cache.items():
    if r.get("agent_ok") is True and r.get("hard") == 1:
        valid_pass.append(qid)
    elif r.get("agent_ok") is True and r.get("hard") == 0:
        valid_fail.append(qid)
    else:
        infra.append(qid)

TRAIN_N = 80  # train 计划 80 题; 有效覆盖 = (有效通过 + 有效失败)/80 = 54/80 = 67.5%
total = len(valid_pass) + len(valid_fail) + len(infra)
assert total == 80, f"closure broken: {len(valid_pass)}+{len(valid_fail)}+{len(infra)}={total}"
assert all(cache[q].get("agent_ok") is True and cache[q].get("hard") == 0 for q in valid_fail), \
    "fail pool 含非合法题"

prev = {}
if os.path.exists(SUMMARY):
    try:
        prev = json.load(open(SUMMARY, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        prev = {}

summary = {
    "model": "glm-5.2",
    "source": "train_s0_cache.json (rebuilt 2026-12-01, #27 收尾; 0 API)",
    "train_n": 80,
    "valid_pass": len(valid_pass),
    "valid_fail": len(valid_fail),
    "infra_fail": len(infra),
    "coverage_cache_completeness": round(total / TRAIN_N, 4),
    "valid_coverage": round((len(valid_pass) + len(valid_fail)) / TRAIN_N, 4),
    "hard_pass": len(valid_pass),
    "fail_pool": sorted(valid_fail, key=int),
    "infra_fail_ids": sorted(infra, key=int),
    "valid_pass_ids": sorted(valid_pass, key=int),
    "note": (
        "54 有效 (=45 通过 + 9 合法失败) / 26 基础设施失败 / 覆盖率 67.5%; "
        "26 题在 600 s 外框内反复超时 (#127/#144), 已裁决不再补跑; "
        "训练侧缺 32.5% 与 Pro test 缺口不可类比 (训练题缺失只削弱失败池采样, 不改变评测口径)。"
    ),
    "stale_fields_dropped": sorted(k for k in prev if k not in
                                   ("model", "train_n", "hard_pass", "fail_pool",
                                    "infra_fail_ids", "only_ids", "attempts_http")),
}
tmp = SUMMARY + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
os.replace(tmp, SUMMARY)
print(json.dumps({k: summary[k] for k in ("valid_pass", "valid_fail", "infra_fail", "valid_coverage")},
                 ensure_ascii=False))
print("fail_pool:", summary["fail_pool"])
