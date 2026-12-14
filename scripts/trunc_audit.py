#!/usr/bin/env python3
"""#201/#205 截断可信度离线审计 (0 API)。

对逐题 calls_arm_*.jsonl / calls_test_s0.jsonl 做三分类, 区分:
  - NORMAL_CAP_FAIL : 正常 token 上限失败 (真实 length/ct>=max); 完全可判, 不是未知
  - REAL_MODEL_FAIL : 模型真实失败 (tests 跑过但没过; 或 hard=0 且未截断)
  - PASS            : hard=1
  - GATEWAY/CONN    : 网关/连接/超时/5xx/429 异常 (agent_ok=False 且 fail_reason 是 infra)
  - TRUNC_DEMOTED   : 被 #201 闸门降级 (agent_ok=False + truncated 或 fail_reason 'truncated(')
  - UNKNOWN         : #205 假阴性候选 —— hard=0, agent_ok=False, 但 meta 表明跑了单测
                      (pass_rate 是有限真值而非 -3, 或 fail_reason 非 infra) → 既非明确截断也非明确
                      模型失败。**不当零截断**: 归为"未知", 在报告里单列并在配对分析中保守处理。

输出: 每臂一行汇总 + 未知样本明细的前若干条。duck-typing 字段 (兼容修复前/后 runner)。

用法: python3 scripts/trunc_audit.py <log1.jsonl> [log2.jsonl ...]
"""
import json
import sys
from collections import Counter

INFRA_KINDS = {"429", "5xx", "timeout", "conn", "api_exhausted", "truncated"}


def classify(row, max_tokens):
    hard = row.get("hard")
    agent_ok = row.get("agent_ok", True)
    fr = row.get("finish_reason")
    ct = row.get("completion_tokens")
    pr = row.get("pass_rate")
    frs = (row.get("fail_reason") or "").lower()
    trunc_flag = bool(row.get("truncated", False))

    is_trunc = (fr == "length") or (isinstance(ct, (int, float)) and ct is not None
                                    and ct >= max_tokens)
    # pass_rate==-3.0 是 run_one/runner 的 infra 哨兵
    is_infra_sentinel = (isinstance(pr, (int, float)) and pr <= -3.0)
    has_real_grade = (not is_infra_sentinel)

    if trunc_flag or "truncated(" in frs:
        return "TRUNC_DEMOTED"
    if agent_ok is True and hard == 1:
        return "PASS"
    if agent_ok is False:
        # infra 类 (含未知但哨兵)
        for k in ("429", "too many requests", "rate limit"):
            if k in frs:
                return "GATEWAY_429"
        if "http 5" in frs or "internalservererror" in frs or "api_error" in frs:
            return "GATEWAY_5xx"
        if "timed out" in frs or "timeout" in frs or "wall-clock" in frs:
            if is_trunc:
                return "NORMAL_CAP_FAIL"
            return "GATEWAY_TIMEOUT"
        if "remote end closed" in frs or "connection" in frs or "urlerror" in frs:
            return "GATEWAY_CONN"
        if is_infra_sentinel and not has_real_grade:
            # agent_ok=False 但无明确 infra 关键词 + 哨兵 → 未知
            return "UNKNOWN"
        if has_real_grade:
            # 跑了单测但 agent_ok=False? 不一致 → 未知
            return "UNKNOWN"
        return "UNKNOWN"
    # agent_ok True but hard != 1
    if hard == 1:
        return "PASS"
    if is_trunc:
        return "NORMAL_CAP_FAIL"
    if has_real_grade:
        return "REAL_MODEL_FAIL"
    return "UNKNOWN"


def audit(path, max_tokens=16384):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # 同一 item 多次补跑: 以最后一条为准 (resubmit 后最终落盘)
    by_id = {}
    for r in rows:
        by_id[str(r.get("item_id"))] = r
    final = list(by_id.values())
    c = Counter(classify(r, max_tokens) for r in final)
    return final, c, len(rows)


def main(paths):
    for p in paths:
        try:
            final, c, n_raw = audit(p)
        except FileNotFoundError:
            print(f"[MISSING] {p}")
            continue
        n = len(final)
        print(f"\n=== {p} ===")
        print(f"  raw_lines={n_raw} unique_items={n}")
        # 聚合显示
        gateway = sum(v for k, v in c.items() if k.startswith("GATEWAY"))
        for k in ["PASS", "REAL_MODEL_FAIL", "NORMAL_CAP_FAIL", "TRUNC_DEMOTED",
                  "UNKNOWN"]:
            if c.get(k):
                print(f"  {k:16s}: {c[k]:5d}  ({c[k]/n:.3%})")
        if gateway:
            ga = {k: v for k, v in c.items() if k.startswith("GATEWAY")}
            print(f"  GATEWAY(incl)   : {gateway:5d}  ({gateway/n:.3%})  {dict(ga)}")
        # 未知样本明细
        unk = [r for r in final if classify(r, 16384) == "UNKNOWN"]
        if unk:
            print(f"  ── UNKNOWN 样本 (前 5) ──")
            for r in unk[:5]:
                print(f"     id={r.get('item_id')} hard={r.get('hard')} pr={r.get('pass_rate')} "
                      f"fr={r.get('finish_reason')} ct={r.get('completion_tokens')} "
                      f"agent_ok={r.get('agent_ok')} frm={r.get('fail_reason','')[:60]}")


if __name__ == "__main__":
    main(sys.argv[1:] or [])
