#!/usr/bin/env python3
"""截断闸门 (#201, 2026-12-10) — 把"假成功截断"从有效结果池里堵出去。纯离线 / 不调 API。

背景见 docs/phase2_issues_202611.md #201 定位段:
  - 传输层 (qwen_stream_patch) 已正确抓到末块 finish_reason;
  - trunc_capture_patch 已把每响应的 finish_reason/usage 存进线程本地 last();
  - 但 backend 主路径不检查 finish_reason, runner 不消费 last(), 写盘只认 agent_ok
    → 截断输出以 agent_ok=True 进 cache。

本模块只提供一个判定 + 一个安全的"改写判定"函数, 由 runner 在 run_one 返回后调用。

设计红线 (与 #201-定位段一致):
  - 截断 ≠ 答错。回放既有 1068 行 call 日志: 482 个 hard=1 题里 474 个也 ct>16384,
    说明长流后仍可能给出可通过答案。因此**绝不把 hard=1 翻成 hard=0**。
  - 闸门只做一件事: 当结果**尚未通过** (hard!=1) 但证据显示本次输出被截断时,
    把"疑似模型失败"降级为"infra/截断, 不计分", 避免污染失败池。
  - usage 缺失 (流式未回 usage 块, ct=None) 时只信 finish_reason, 不凭空判截断。
"""
from __future__ import annotations


def is_truncated(finish_reason, completion_tokens, max_tokens) -> bool:
    """本次调用是否疑似被上限截断。

    - finish_reason == "length"           → 服务端明确报"到长度上限", 截断。
    - completion_tokens >= max_tokens     → token 用量顶到上限 (>= 而非 >: 服务端计数常含
                                             一个未落 content 的收尾 token)。
    - ct 为 None (usage 缺失)              → 仅凭 finish_reason 判断, 不判截断。
    """
    fr = (finish_reason or "").lower()
    if fr == "length":
        return True
    if completion_tokens is not None and max_tokens is not None:
        try:
            return int(completion_tokens) >= int(max_tokens)
        except (TypeError, ValueError):
            return False
    return False


def apply(res, finish_reason, completion_tokens, max_tokens) -> tuple[dict, bool]:
    """在 run_one 返回的结果上应用截断闸门 (原地可, 但返回新语义清晰)。

    返回 (res_out, demoted)。demoted=True 表示该行被从"模型失败"降为"infra/截断"。

    规则:
      - 若本次未截断 → 原样返回 (demoted=False)。
      - 若已截断但结果 hard==1 (真通过) → **不改写** (截断≠答错), demoted=False。
      - 若已截断且 hard!=1 (未通过) → 降级:
            hard=0, pass_rate=-3.0 (与既有 classify_fail infra 口径一致),
            agent_ok=False, fail_reason="truncated(...)" , truncated=True。
        这样该题不会以"agent_ok=True 的模型失败"进有效 cache, 而是走 resubmit / 标 infra。
    """
    if not is_truncated(finish_reason, completion_tokens, max_tokens):
        return res, False
    # 截断但真的 hard=1: 通过是可信的, 不动。
    if res.get("hard") == 1:
        return res, False
    out = dict(res)
    out.update({
        "hard": 0,
        "pass_rate": -3.0,
        "agent_ok": False,
        "truncated": True,
        "fail_reason": (f"truncated(finish_reason={finish_reason}, "
                        f"completion_tokens={completion_tokens}, max={max_tokens}) "
                        f"| orig_fail={str(res.get('fail_reason', ''))[:120]}"),
    })
    return out, True


def _selftest() -> None:
    # length 明确截断
    assert is_truncated("length", 50, 16384)
    # ct 顶上限
    assert is_truncated("stop", 16384, 16384)
    assert is_truncated("stop", 20000, 16384)
    # 正常
    assert not is_truncated("stop", 685, 16384)
    # usage 缺失且无 length → 不判截断
    assert not is_truncated(None, None, 16384)
    assert is_truncated("length", None, 16384)

    # 应用: 截断 + hard=1 → 不改写
    r, d = apply({"hard": 1, "pass_rate": 1.0, "agent_ok": True}, "length", 20000, 16384)
    assert d is False and r["hard"] == 1
    # 截断 + hard=0 → 降级
    r, d = apply({"hard": 0, "pass_rate": 0.0, "agent_ok": True}, "length", 20000, 16384)
    assert d is True and r["agent_ok"] is False and r["pass_rate"] == -3.0 and r["truncated"]
    # 未截断 → 原样
    r, d = apply({"hard": 1, "pass_rate": 1.0, "agent_ok": True}, "stop", 685, 16384)
    assert d is False and r["hard"] == 1
    print("trunc_gate selftest OK")


if __name__ == "__main__":
    _selftest()
