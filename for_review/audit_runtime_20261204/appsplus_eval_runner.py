"""APPS-Plus 统一评测 runner (P0-2, 0 API 设计; 与生产 evaluator 同契约)。

本模块**不改动**冻结的 `tf_skill_optimizer_appsplus.py`; 它是修复后路径的独立实现,
以 `rg_` 前缀命名 (regression config), 供 eval_a/b 脚本在显式 opt-in 后使用。
凡改变模型实际输入的修复 → 新实验配置 (manifest v2 记录 runner/rules 版本哈希)。

与生产 `_evaluate_d5` 的差异 (仅此三处, 其余逐行对齐):
  1. 路由: 生产按 `isinstance(ast.literal_eval(stdin[0]), list)` 猜; 这里按题目契约
     (appsplus_contract_oracle.route, 题面签名 + pipe 提示词) 判定。list 字面量但对不上
     签名的 pipe 题不再被误送 fn-call harness。
  2. 参考解入口守卫 (apply_entry_guard) **不在此使用** —— 它只服务 raw_solution 的 oracle
     校验; 模型作答一律按原样判分, 避免改变被测对象。
  3. 返回值额外携带 route / route_evidence / n_pairs / rules_version, 其余键
     {hard, soft, pass_rate, fail_reason, error_type, code} 与生产完全一致。

证据持久化: `persist_record` 写 response / extracted_code / per-item 结果 / 异常 / 版本哈希,
`JsonlResume` 支持断点续跑 (按 id 去重, 只保留最后一次)。
"""
import hashlib
import importlib.util
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "code")):
    if _p not in sys.path:
        sys.path.append(_p)

# 注意: `code/` 下另有一份同名的旧版 tf_skill_optimizer_appsplus.py (720 行, 无 _evaluate_fn_call),
# sys.path 顺序不同就会解析到它 (2026-12-01 实测: 先插 code/ 则解析到旧版)。
# 生产实现按绝对路径加载, 保证 RULES_HASH 指向的文件唯一。
_PROD_PATH = os.path.join(_HERE, "tf_skill_optimizer_appsplus.py")
_spec = importlib.util.spec_from_file_location("tf_skill_optimizer_appsplus", _PROD_PATH)
_prod = importlib.util.module_from_spec(_spec)
sys.modules["tf_skill_optimizer_appsplus"] = _prod  # 强制覆盖, 以本目录的生产文件为准
_spec.loader.exec_module(_prod)
if not hasattr(_prod, "_evaluate_fn_call"):
    raise ImportError(f"生产文件 {_PROD_PATH} 缺 _evaluate_fn_call, 拒绝静默降级")
import appsplus_contract_oracle as _oracle  # noqa: E402

RULES_VERSION = "runner_v2_contract_route"


def version_hash():
    """runner + oracle + 生产 evaluator 三份源码的合并 SHA256 (写入每条结果)。"""
    h = hashlib.sha256()
    for p in (__file__, _oracle.__file__, _prod.__file__):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


RULES_HASH = version_hash()


def route_item(test_code: str, question: str, starter_code: str = ""):
    """契约路由。返回 (task_type, evidence); test_code 非 JSON 时返回 ('stdin', 'test_code_not_json')。"""
    try:
        obj = json.loads(test_code)
        si = (obj.get("stdin") or [""])[0]
    except Exception:
        return "stdin", "test_code_not_json"
    r = _oracle.route(si, question or "", starter_code or "")
    ev = r["route_evidence"] + (" | " + ",".join(r["tags"]) if r["tags"] else "")
    return r["task_type"], ev


def evaluate(prediction_text: str, test_code: str, question: str, starter_code: str = "") -> dict:
    """与生产 evaluator 同契约的统一入口。"""
    tt, ev = route_item(test_code, question, starter_code)
    if tt == "stdin":
        r = _prod.appsplus_evaluate(prediction_text, test_code)
    else:
        r = _prod._evaluate_fn_call(prediction_text, test_code, question)
    out = {"hard": r.get("hard"), "soft": r.get("soft"), "pass_rate": r.get("pass_rate"),
           "fail_reason": r.get("fail_reason", ""), "error_type": r.get("error_type", ""),
           "code": r.get("code", "")}
    out.update({"route": tt, "route_evidence": ev, "rules_version": RULES_VERSION,
                "rules_hash": RULES_HASH})
    return out


# ---------------------------------------------------------------- 证据持久化

def persist_record(path_dir: str, rec: dict):
    """一条完整记录落盘: response / extracted_code / 判分 / 异常 / 版本哈希。"""
    os.makedirs(path_dir, exist_ok=True)
    rid = str(rec["id"])
    with open(os.path.join(path_dir, f"{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)


def make_record(item: dict, skill_content: str, response, usage, err, delay_s, stage: str) -> dict:
    """把一次生成 + 判分封装成可续跑记录。err 非空视为 infra 失败 (agent_ok=False)。"""
    ev = {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "fail_reason": "", "error_type": "Infra",
          "code": ""}
    if err is None:
        try:
            ev = evaluate(response, item["test_code"], str(item.get("question", "")),
                          str(item.get("starter_code", "") or ""))
        except Exception as e:  # evaluator 自身异常必须显式记录, 不吞成 0 分
            ev = {"hard": 0, "soft": 0.0, "pass_rate": -3.0, "fail_reason": f"evaluator_exception: {e!r}",
                  "error_type": "EvaluatorException", "code": ""}
            err = f"evaluator_exception: {e!r}"
    return {
        "id": str(item["id"]), "stage": stage,
        "difficulty": item.get("difficulty", "?"),
        "skill_hash": hashlib.sha256((skill_content or "").encode()).hexdigest()[:16],
        "response": response, "extracted_code": ev.get("code", ""),
        "eval": {k: ev.get(k) for k in ("hard", "soft", "pass_rate", "fail_reason",
                                        "error_type", "route", "route_evidence")},
        "hard": ev.get("hard"), "soft": ev.get("soft"), "pass_rate": ev.get("pass_rate"),
        "agent_ok": err is None, "fail_reason": (ev.get("fail_reason") or "")[:200],
        "infra_error": err,
        "usage": usage or {}, "delay_s": delay_s,
        "rules_version": RULES_VERSION, "rules_hash": RULES_HASH,
    }


class JsonlResume:
    """断点续跑: 读已有 jsonl, 已完成 id 不再请求。"""

    def __init__(self, path):
        self.path = path
        self.done = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                        self.done[str(r["id"])] = r
                    except Exception:
                        continue

    def pending(self, ids):
        return [i for i in ids if str(i) not in self.done]

    def append(self, rec):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.done[str(rec["id"])] = rec


def summarise(records):
    """与生产同口径的汇总: hard 均值 / pass_rate 均值 / infra 计数 / 路由分布。"""
    from collections import Counter
    rs = list(records)
    ok = [r for r in rs if r.get("agent_ok") is True]
    return {
        "n": len(rs), "n_agent_ok": len(ok), "n_infra": len(rs) - len(ok),
        "hard_mean_all": round(sum(int(r["hard"] or 0) for r in rs) / max(1, len(rs)), 4),
        "hard_mean_valid": round(sum(int(r["hard"] or 0) for r in ok) / max(1, len(ok)), 4),
        "pass_rate_mean": round(sum(float(r.get("pass_rate") or 0) for r in ok) / max(1, len(ok)), 4),
        "by_route": dict(Counter(r["eval"]["route"] for r in rs if r.get("eval"))),
        "rules_hash": RULES_HASH,
    }
