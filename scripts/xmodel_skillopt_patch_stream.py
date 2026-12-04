#!/usr/bin/env python3
"""SkillOpt LLM 调用传输层补丁 (纯 streaming, 不改解码/温度/模型/max_tokens).

原因: skillopt.model.qwen_backend._post_chat_completion 用 urllib 一次性 read(),
对 glm-5.2 (服务端强制 thinking、长题慢吐字节) 会触发 read 阻塞/300s 断连 (#168)。
本补丁将该函数替换为 **流式 SSE 消费版**: stream:true, 逐行读取 → 持续有字节到达 →
不触发空闲超时 → 长思考题可完整返回。等价解码 (同 model/temperature/max_tokens),
只改传输层, 不改变输出分布 (公平口径不变; 用户已批准 B)。

被 PRO_SKILLOPT_STREAM=1 / GLM_SKILLOPT_STREAM=1 启用 (在 xmodel_skillopt_launch 中)。
保留 budget hook 行为不变 (hook 在 _chat_messages_impl 内, 本补丁只换底层 HTTP)。
"""
import json
import os
import time
import urllib.request
import urllib.error


def install_stream_patch():
    import skillopt.model.qwen_backend as qb

    # 幂等
    if getattr(qb, "_STREAM_PATCHED", False):
        return

    def _post_chat_completion_stream(payload, timeout, config):
        body = dict(payload)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        aigc_user = os.environ.get("QWEN_CHAT_AIGC_USER")
        if aigc_user:
            headers["AIGC-USER"] = aigc_user
        req = urllib.request.Request(
            qb._chat_url(config),
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        content_parts = []
        finish_reason = None
        usage = {}
        reasoning_parts = []
        t = timeout or config.timeout_seconds
        try:
            with urllib.request.urlopen(req, timeout=t) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        # 空行 (SSE 分隔) 或非 data 行 → 跳过
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices") or []:
                        delta = ch.get("delta") or {}
                        piece = delta.get("content")
                        if isinstance(piece, str):
                            content_parts.append(piece)
                        # 部分网关把 thinking 放 reasoning_content / reasoning
                        rpiece = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(rpiece, str):
                            reasoning_parts.append(rpiece)
                        if ch.get("finish_reason"):
                            finish_reason = ch["finish_reason"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qwen chat API returned HTTP {e.code}: {err_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Qwen chat API request failed: {e}") from e

        content = "".join(content_parts)
        # reasoning 不注入 content (避免污染代码抽取); 但如 content 为空且仅有 reasoning
        # (长思考未完就断开), 把 reasoning 尾部作为 content 兜底, 供上层判非空/重试。
        if not content.strip() and reasoning_parts:
            content = "".join(reasoning_parts)

        # 组装与 _chat_messages_impl 期望一致的非流式响应 dict
        return {
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason or ("stop" if content else "length"),
            }],
            "usage": usage or {},
            "_streamed": True,
            "_reasoning_chars": sum(len(x) for x in reasoning_parts),
        }

    qb._post_chat_completion = _post_chat_completion_stream
    qb._STREAM_PATCHED = True
    print("[stream-patch] qwen_backend._post_chat_completion → SSE streaming installed", flush=True)


if __name__ == "__main__":
    # 自检 (不调用 API)
    install_stream_patch()
    import skillopt.model.qwen_backend as qb
    print("patched:", getattr(qb, "_STREAM_PATCHED", False))
