#!/usr/bin/env python3
"""GLM thinking-off 传输层补丁 (用户裁决 2026-12: 关闭 GLM-5.2 服务端 thinking, 保留 16384+流式)。

qwen_backend.chat_once 在 enable_thinking=True 时注入 `chat_template_kwargs.enable_thinking=True`
(开启思考), 但**没有任何关闭通道** —— enable_thinking=False 时该字段被直接省略 → 网关用
server_default (对 glm-5.2 即开思考)。本补丁在 _post_chat_completion 入口改写 payload, 让实际
发出的 HTTP body 显式携带 `chat_template_kwargs.enable_thinking=False`, 从而真正关闭思考。

⚠️ 安装顺序 (关键): 必须在 qwen_stream_patch.install() **之后**安装本补丁。理由:
qwen_stream_patch 把 `_post_chat_completion` 换成 `_post`, 其流式分支直接调用
`_stream_post(url, payload, ...)` **不经过**内层 `_post_chat_completion`; 只有非流式分支走
`orig`。若本补丁装在 stream patch 之下, 流式请求 (GLM 的实际路径) 会绕过本补丁 → 字段丢失。
装在最外层后, 所有流式/非流式请求体都经本补丁改写, 实测 (mock) 确认 `stream=True` 载荷带
`chat_template_kwargs.enable_thinking=False`。

仅作用于显式 install 的进程 (GLM runner), 对 Pro 零影响; 不改 evolver / run_one / max_tokens。
"""
from __future__ import annotations

import threading

_installed = False
_lock = threading.Lock()


def install(qwen_backend, *, enable_thinking: bool = False) -> None:
    """包装 qwen_backend._post_chat_completion, 强制请求体 thinking 开关 (最外层)。"""
    global _installed
    with _lock:
        if _installed:
            return
        orig = qwen_backend._post_chat_completion

        def _post_thinking(payload, timeout, config):
            p = dict(payload)
            p["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
            return orig(p, timeout, config)

        qwen_backend._post_chat_completion = _post_thinking
        _installed = True


def is_installed() -> bool:
    return _installed
