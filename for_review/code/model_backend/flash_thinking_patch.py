"""Flash (deepseek_v4) Thinking transport patch — 2026-12-14.

实证 (docs/flash_thinking_verified_20261214.md):
  * 开思考字段 = top-level `thinking:{type:"enabled"}` (reasoning field 非空, reasoning_tokens>0)。
    `chat_template_kwargs.enable_thinking` / `reasoning_effort` 在 deepseek_v4 部署上**均被忽略**。
  * 必须 **流式** (SSE)；非流式请求在该部署上不出结果。
  * 模型在 LiveMath 定理题上推理 9k~120k+ tokens: 题短则 stop, 题难则打满预算 (length)。

补丁只改传输层 (thinking 字段 + 流式 + SSE 聚合)，不改温度/模型/预算，公平口径不变。
parse/send 完整: content → content, reasoning_content|reasoning → reasoning_content, usage/结束状态 保留。
安装: `install(qwen_backend, enable_thinking=True)`，须在任何真实调用前。幂等。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def aggregate_sse(raw) -> dict:
    """把 SSE 文本聚合为与非流式响应同形的 dict (choices[0].message + usage + finish_reason)。

    raw 通常为 str (原始实现返回 resp.read().decode()); 也接受已解析的 dict/bytes (幂等)。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if not isinstance(raw, str):
        return raw
    if not raw.lstrip().startswith("data:"):
        try:  # 已是 JSON 文本
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    content, reasoning, finish, usage, model = [], [], None, {}, None
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            j = json.loads(data)
        except json.JSONDecodeError:
            continue
        model = j.get("model") or model
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices") or []:
            finish = ch.get("finish_reason") or finish
            d = ch.get("delta") or ch.get("message") or {}
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                reasoning.append(rc)
            if d.get("content"):
                content.append(d["content"])
    msg = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    return {
        "id": "sse-aggregated",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": usage,
    }


def install(qb, enable_thinking: bool = True) -> None:
    if getattr(qb, "_flash_patch_installed", False):
        return

    def _patched_post(payload, timeout, config):
        p = dict(payload)
        p["stream"] = True
        p["stream_options"] = {"include_usage": True}
        p["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}
        # 原始 _post_chat_completion 自身会 json.loads(raw) → SSE 文本在到达我们之前就抛错,
        # 故不能包裹它; 此处直接发 HTTP (复用其 helper 与同一 AIGC-USER 认证头), 自行聚合 SSE。
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        aigc_user = os.environ.get("QWEN_CHAT_AIGC_USER")
        if aigc_user:
            headers["AIGC-USER"] = aigc_user
        req = urllib.request.Request(
            qb._chat_url(config),
            data=json.dumps(p, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or config.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qwen chat API returned HTTP {e.code}: {body[:500]}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Qwen chat API request failed: {e}") from e
        return aggregate_sse(raw)

    # _chat_messages_impl / chat_target 通过模块全局解析 _post_chat_completion → 替换模块属性即生效。
    qb._post_chat_completion = _patched_post
    qb._flash_patch_installed = True
    print(f"[flash-thinking-patch] installed (thinking={'on' if enable_thinking else 'off'}, stream=True)", flush=True)
