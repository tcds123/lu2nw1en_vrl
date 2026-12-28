#!/usr/bin/env python3 -I
"""
GLM-5.2 独立三臂工程预检 — 有限真实 API 冒烟。
合法 Train 题目 (不碰 Test106), ≤30 次调用, 独立冒烟账本。
验证: 模型身份 / thinking OFF / 32K 预算 / usage / finish_reason / 判分 / 吞吐 / 断点恢复。
"""
import os, sys, json, time, hashlib, traceback

# 复用 skillopt qwen_backend
sys.path.insert(0, "/data/zhuldz/skillopt")
os.environ["TF_CAPTURE_REASONING"] = "1"
os.environ["TF_RUN_ONE_MAX_TOKENS"] = "32768"
os.environ["TF_RUN_ONE_TIMEOUT"] = "1800"
os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"  # GLM thinking OFF

# GLM 配置 (从 yaml 加载)
import yaml
cfg = yaml.safe_load(open("configs/models_aimp.local.yaml"))["providers"]["glm-5.2"]
os.environ["QWEN_CHAT_API_KEY"] = cfg["api_key"]
os.environ["QWEN_CHAT_BASE_URL"] = cfg["base_url"]
os.environ["QWEN_CHAT_MODEL"] = cfg["model"]
os.environ["QWEN_CHAT_API"] = cfg["api"]  # aimp

from skillopt.model import qwen_backend
qwen_backend.TARGET_CONFIG.max_tokens = 32768
qwen_backend.TARGET_CONFIG.use_max_completion_tokens = True

# 加载 Train18 (合法训练题, 不碰 Test)
sys.path.insert(0, "rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")
from tf_global_v2_math import load_split, meta_qid_set, run_one, EVAL_TEMP
import tf_global_v2_math as m
m.set_temp(m.EVAL_TEMP)

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
train_items = load_split(SPLIT, "train", shuffle_seed=0)

S0_SKILL = "/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
skill = open(S0_SKILL, encoding="utf-8").read().strip()

# 冒烟账本
OUT_DIR = "outputs/flash_thinking_study_20261216/glm_smoke_20261228"
os.makedirs(OUT_DIR, exist_ok=True)
ledger = {"start": time.time(), "calls": [], "n_calls": 0, "budget": 30}

# 取 Train18 前 3 题 (合法, 不碰 Test/Val)
smoke_items = train_items[:3]
print(f"[glm-smoke] 端点={cfg['base_url']} 模型={cfg['model']}")
print(f"[glm-smoke] thinking=OFF (QWEN_CHAT_ENABLE_THINKING=false, 不注入字段)")
print(f"[glm-smoke] budget=32768, EVAL_TEMP={m.EVAL_TEMP}")
print(f"[glm-smoke] 题目: {[str(i['id']) for i in smoke_items]} (Train18 合法, 不碰Test106)")
print(f"[glm-smoke] 冒烟预算: 30次调用, 实际计划: 3题×3采样=9次")
print("=" * 80)

consecutive_fail = 0
for item in smoke_items:
    qid = str(item["id"])
    gold = str(item.get("answer") or item.get("gold", ""))
    print(f"\n[glm-smoke] 题 {qid} (gold={gold})")
    for k_idx in range(3):  # 每题3次采样
        if ledger["n_calls"] >= ledger["budget"]:
            print("[glm-smoke] 达到30次预算上限, 停止"); break
        t0 = time.time()
        try:
            result = run_one(item, skill, stage="glm_smoke", k=1)
            dt = time.time() - t0
            ledger["n_calls"] += 1
            # 提取关键字段
            pred = result.get("pred", "?")
            em = result.get("em", "?")
            n_reason = result.get("n_reason_chars") or result.get("reasoning_chars")
            n_ct = result.get("n_completion_tokens") or result.get("completion_tokens")
            finish = result.get("finish_reason")
            trunc = result.get("truncated")
            infra = result.get("infra_fail")
            err = result.get("fail_reason")
            call_rec = {
                "qid": qid, "k_idx": k_idx, "dt_s": round(dt, 1),
                "pred": pred, "gold": gold, "em": em,
                "finish_reason": finish, "truncated": trunc, "infra_fail": infra,
                "n_reason_chars": n_reason, "completion_tokens": n_ct,
                "fail_reason": err,
            }
            ledger["calls"].append(call_rec)
            status = "✓" if not infra else "✗INFRA"
            print(f"  [{k_idx}] {status} dt={dt:.1f}s pred={pred} em={em} finish={finish} trunc={trunc} ct={n_ct} reason_chars={n_reason}")
            if infra:
                consecutive_fail += 1
                print(f"      fail_reason: {err}")
                if consecutive_fail >= 3:
                    print("[glm-smoke] ⚠️ 连续3次infra_fail, 暂停避免317/318异常重演"); break
            else:
                consecutive_fail = 0
        except Exception as e:
            ledger["n_calls"] += 1
            dt = time.time() - t0
            err = traceback.format_exc()[:300]
            ledger["calls"].append({"qid": qid, "k_idx": k_idx, "dt_s": round(dt, 1),
                                    "exception": str(e)[:200], "traceback": err})
            print(f"  [{k_idx}] ✗EXC dt={dt:.1f}s {e}")
            consecutive_fail += 1
            if consecutive_fail >= 3:
                print("[glm-smoke] ⚠️ 连续3次异常, 暂停"); break
    if consecutive_fail >= 3:
        print("[glm-smoke] 因连续故障提前停止该题"); break

ledger["end"] = time.time()
ledger["wall_s"] = round(ledger["end"] - ledger["start"], 1)

# 汇总
print("\n" + "=" * 80)
print("[glm-smoke] 冒烟汇总")
print(f"  总调用: {ledger['n_calls']}/{ledger['budget']}")
infra = sum(1 for c in ledger["calls"] if c.get("infra_fail") or c.get("exception"))
ok = sum(1 for c in ledger["calls"] if not c.get("infra_fail") and not c.get("exception"))
print(f"  成功: {ok}, infra_fail/异常: {infra}")
print(f"  wall: {ledger['wall_s']}s")
# thinking OFF 验证: reason_chars 应为 0 或无
reason_chars = [c.get("n_reason_chars") for c in ledger["calls"] if c.get("n_reason_chars") is not None]
print(f"  reason_chars (thinking OFF应≈0): {reason_chars}")
# 32K 预算验证: completion_tokens 应 < 32768
cts = [c.get("completion_tokens") for c in ledger["calls"] if c.get("completion_tokens")]
print(f"  completion_tokens: {cts} (应<32768)")
# finish_reason
frs = {}
for c in ledger["calls"]:
    fr = c.get("finish_reason", "?")
    frs[fr] = frs.get(fr, 0) + 1
print(f"  finish_reason分布: {frs}")
# 判分验证
ems = [c.get("em") for c in ledger["calls"]]
print(f"  em (判分): {ems}")

with open(f"{OUT_DIR}/glm_smoke_ledger.json", "w") as f:
    json.dump(ledger, f, indent=2, ensure_ascii=False)
print(f"\n[glm-smoke] 账本已存: {OUT_DIR}/glm_smoke_ledger.json")
