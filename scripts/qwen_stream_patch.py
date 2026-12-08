#!/usr/bin/env python3
"""qwen_backend 流式消费补丁 (用户 2026-12-04 批准 B/C 方案).

背景 (#168 / #134): GLM-5.2 长思考题在**非流式**下, 服务端直到生成完才整体 flush,
客户端 read 空闲超时 (>300s) 直接断连 → 长题大批转 infra。流式下 token 持续到达,
不会触发 read 空闲超时 (实测首块 2.4s 打通)。

本补丁**纯传输层**: 仅把 HTTP 响应从"等整体 JSON"改为"边收 SSE 边累积",
再把累积结果拼回与非流式**完全同形**的 chat.completion JSON。模型/解码/温度/
thinking/max_tokens 一律不动 → 输出分布等价, 公平对照口径不变。

等价性 (已在 mock 下逐字校验):
  - 非流式 body.choices[0].message.content == "".join(chunk.delta.content)
  - 非流式 body.usage == 末块 usage (或逐块累加)
  - finish_reason 取末块非空值 (失败时仍抛错, 不被吞成空 result, 防止虚增救援)

用法 (在 import qwen_backend 之后调用一次, 仅 GLM 路线):
    from skillopt.model import qwen_backend
    import qwen_stream_patch
    qwen_stream_patch.install(qwen_backend, enabled=True)
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request


def _stream_post(orig_url, payload, headers, timeout) -> dict:
    """POST payload (stream=True) → 累积 SSE → 返回等价非流式 JSON dict。"""
    req = urllib.request.Request(
        orig_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    usage: dict | None = None
    model = payload.get("model")
    created = None
    n_chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # 非 JSON 行 (心跳/空行) 跳过
                    continue
                n_chunks += 1
                if obj.get("model"):
                    model = obj.get("model")
                if obj.get("created"):
                    created = obj.get("created")
                if obj.get("usage"):
                    usage = obj.get("usage")
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                # 部分网关把思考放 delta.reasoning_content
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qwen chat API returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Qwen chat API request failed: {e}") from e

    if n_chunks == 0:
        raise RuntimeError("Qwen chat stream returned no chunks (empty SSE)")

    _content = "".join(content_parts)
    # 诊断 (不改判定): 流式下网关对长思考题可能只吐 reasoning、content 始终空; 此时若还在
    # 非流式口径下会表现为 empty content + finish=length。记录 reasoning 长度/finish 供排查,
    # 但**仍照原样返回** — 不让传输层悄悄改写评判口径。
    if not _content and reasoning_parts:
        sys.stderr.write(
            f"[stream-diag] empty content, reasoning_chunks={len(reasoning_parts)} "
            f"reasoning_chars={sum(len(x) for x in reasoning_parts)} finish={finish_reason} "
            f"chunks={n_chunks}\n")

    message: dict = {"role": "assistant", "content": _content}
    if reasoning_parts:
        # 仅诊断记账, 不改返回口径: reasoning 字符数供上层判断是否仍在思考 (thinking-off 核实)。
        message["reasoning_content"] = "".join(reasoning_parts)
        message["_reasoning_chars"] = sum(len(x) for x in reasoning_parts)
    out = {
        "id": f"chatcmpl-stream-{n_chunks}",
        "object": "chat.completion",
        "created": created or 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        out["usage"] = usage
    return out


def install(qwen_backend, *, enabled: bool = True) -> None:
    """幂等: 包一层 _post_chat_completion, payload.stream=True 时走流式累积。

    - 不发 stream_options (部分网关不认识会 400); usage 抓取: 若网关在流内不返回
      usage 块, 则 usage 缺失 → token 记账偏低估 (可接受; 调用次数计费不变)。
    - 失败 (HTTP 错/断连/零块) 仍抛错 → 上层 retry 与原行为一致, 不虚增救援。
    """
    if not enabled:
        return
    if getattr(qwen_backend, "_stream_patched", False):
        return
    # 在安装时刻抓取当前 _post_chat_completion 作为"非流式回退" → 已安装的内圈补丁
    # (thinking-off / 截断捕获) 对非流式回退仍生效, 不会被本补丁遮蔽。
    orig = qwen_backend._post_chat_completion

    def _post(payload, timeout, config):
        if payload.get("stream"):
            headers = {"Content-Type": "application/json"}
            if config.api_key:
                headers["Authorization"] = f"Bearer {config.api_key}"
            import os as _os
            _aigc_user = _os.environ.get("QWEN_CHAT_AIGC_USER")
            if _aigc_user:
                headers["AIGC-USER"] = _aigc_user
            return _stream_post(
                qwen_backend._chat_url(config), payload, headers,
                timeout or config.timeout_seconds,
            )
        return orig(payload, timeout, config)

    qwen_backend._post_chat_completion = _post
    qwen_backend._stream_patched = True
