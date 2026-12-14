#!/usr/bin/env python3
"""Flash V4.1 Thinking payload 补丁 (2026-12-10).

qwen_backend 在 enable_thinking=True 时只写 `chat_template_kwargs={"enable_thinking": True}`,
但 DeepSeek-V4.1-Flash 实际识别的是 `chat_template_kwargs={"thinking": true, "reasoning_effort": N}`。
本补丁包装 qwen_backend._post_chat_completion, 把所有请求体的 chat_template_kwargs 改成文档格式,
并显式携带 reasoning_effort。仅作用于显式 install 的进程 (Flash thinking runner)。

安装顺序 (关键): 必须在 qwen_stream_patch.install() **之后** (最外层), 否则流式分支绕过本补丁。
"""
from __future__ import annotations

import threading

_installed = False
_lock = threading.Lock()


def install(qwen_backend, *, reasoning_effort: int = 5, thinking: bool = True) -> None:
    global _installed
    with _lock:
        if _installed:
            return
        orig = qwen_backend._post_chat_completion

        def _post_thinking(payload, timeout, config):
            p = dict(payload)
            p["chat_template_kwargs"] = {"thinking": bool(thinking),
                                         "reasoning_effort": reasoning_effort}
            return orig(p, timeout, config)

        qwen_backend._post_chat_completion = _post_thinking
        _installed = True


def is_installed() -> bool:
    return _installed
