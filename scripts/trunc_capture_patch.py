#!/usr/bin/env python3
"""截断捕获补丁 — 暴露每调用的 finish_reason / completion_tokens (只读诊断, 不改判定)。

背景: run_one (只读生产代码) 调 chat_target() 返回 (text, usage_info); usage_info 只含
prompt/completion/total tokens, **不含 finish_reason**。流式补丁把 finish_reason 放进了
返回 JSON 的 choices[0].finish_reason, 但 _chat_messages_impl 不透传。

本补丁包住 qwen_backend._post_chat_completion (必须装在流式补丁**外层/之后**, 即最外圈),
把每个响应的 finish_reason + usage 记进线程本地槽 (`last()` 取最近一次)。runner 在 run_one
返回后立刻读 `last()` 可得该 item 的截断证据。**纯观测, 不改返回值、不改 payload。**

分类用途 (调用方自己做):
  finish_reason == "length" 或 completion_tokens >= max_tokens
      → 疑似 harness 截断 (模型被 cap 截断, 非"合法解错"), 须人工裁定重跑/剔除,
        绝不能默认当成 agent_ok=True 的模型失败计入失败池。
"""
from __future__ import annotations

import threading

_tls = threading.local()


def install(qwen_backend) -> None:
    if getattr(qwen_backend, "_trunc_capture_patched", False):
        return
    inner = qwen_backend._post_chat_completion

    def _post(payload, timeout, config):
        data = inner(payload, timeout, config)
        fr = None
        usage = None
        reasoning_chars = None
        try:
            choices = data.get("choices") or []
            if choices:
                fr = choices[0].get("finish_reason")
                # 流式补丁在 message 注入 _reasoning_chars (诊断); 非流式路径无此键。
                reasoning_chars = (choices[0].get("message") or {}).get("_reasoning_chars")
            usage = data.get("usage")
        except Exception:  # noqa: BLE001 — 诊断失败不影响主流程
            pass
        # 按 attempt 累加 token (retry 时每次尝试都计; 该 sink 每次 _chat_messages_impl 调用重置)。
        u = usage or {}
        _tls.pt = getattr(_tls, "pt", 0) + int(u.get("prompt_tokens") or 0)
        _tls.ct = getattr(_tls, "ct", 0) + int(u.get("completion_tokens") or 0)
        _tls.ntries = getattr(_tls, "ntries", 0) + 1
        _tls.last = {"finish_reason": fr, "usage": usage, "reasoning_chars": reasoning_chars}
        return data

    qwen_backend._post_chat_completion = _post
    qwen_backend._trunc_capture_patched = True


def last() -> dict:
    """最近一次 HTTP 响应的 {finish_reason, usage} (线程本地); 无则 {}。"""
    return dict(getattr(_tls, "last", {}) or {})


def reset() -> None:
    """逐题开始时清空所有线程本地记账 (last + 累计 token), 使 totals() 从 0 起算。"""
    _tls.last = {}
    _tls.pt = 0
    _tls.ct = 0
    _tls.ntries = 0


def totals() -> dict:
    """自上次 reset 以来该线程累计的 token {prompt_tokens, completion_tokens} (含所有 attempt)。
    用于 item 级记账 — 修复 get_token_summary 进程级累加在并发下不可隔离的旧 bug。"""
    return {"prompt_tokens": getattr(_tls, "pt", 0),
            "completion_tokens": getattr(_tls, "ct", 0),
            "n_tries": getattr(_tls, "ntries", 0)}
