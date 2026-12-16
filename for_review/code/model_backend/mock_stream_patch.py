#!/usr/bin/env python3
"""qwen_stream_patch 等价性 Mock (0 API). 用假 SSE 字节流喂 _stream_post, 校验:
非流式同形 JSON、content 拼接、finish_reason 取末非空、usage 解析、失败必抛错。"""
import io
import json
import sys

import qwen_stream_patch as P

results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def sse(*objs, done=True):
    lines = []
    for o in objs:
        lines.append(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n")
    if done:
        lines.append(b"data: [DONE]\n\n")
    return lines


class FakeResp:
    def __init__(self, lines):
        self._lines = lines
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def __iter__(self):
        return iter(self._lines)


def run_stream(lines):
    import urllib.request
    orig = urllib.request.urlopen
    urllib.request.urlopen = lambda req, timeout=None: FakeResp(lines)
    try:
        return P._stream_post("http://x", {"model": "glm-5.2"}, {}, 10)
    finally:
        urllib.request.urlopen = orig


# T1: 基本 content 拼接 + finish_reason + usage
lines = sse(
    {"model": "glm-5.2", "choices": [{"delta": {"role": "assistant", "content": "Hel"}}]},
    {"model": "glm-5.2", "choices": [{"delta": {"content": "lo w"}, "finish_reason": None}]},
    {"choices": [{"delta": {"content": "orld"}, "finish_reason": "stop"}],
     "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}},
)
o = run_stream(lines)
check("T1 content", o["choices"][0]["message"]["content"] == "Hello world", o["choices"][0]["message"]["content"])
check("T1 finish", o["choices"][0]["finish_reason"] == "stop")
check("T1 usage", o["usage"]["completion_tokens"] == 5)
check("T1 object", o["object"] == "chat.completion")

# T2: 非流式等价: content == "".join(deltas) — 用 reasoning 分块
lines = sse(
    {"choices": [{"delta": {"content": "A"}}]},
    {"choices": [{"delta": {"content": "B"}, "finish_reason": None}]},
    {"choices": [{"delta": {}, "finish_reason": "length"}]},
)
o = run_stream(lines)
check("T2 join", o["choices"][0]["message"]["content"] == "AB")
check("T2 finish length", o["choices"][0]["finish_reason"] == "length")

# T3: 末尾 reasoning_content 字段保留 (网关若放 reasoning)
lines = sse(
    {"choices": [{"delta": {"reasoning_content": "think...", "content": None}}]},
    {"choices": [{"delta": {"content": "ans"}, "finish_reason": "stop"}]},
)
o = run_stream(lines)
check("T3 reasoning", o["choices"][0]["message"].get("reasoning_content") == "think...")
check("T3 content", o["choices"][0]["message"]["content"] == "ans")

# T4: 空 SSE → 必抛错 (不吞成空 result → 防虚增救援)
import urllib.error
try:
    run_stream([])
    check("T4 empty raises", False)
except RuntimeError as e:
    check("T4 empty raises", "no chunks" in str(e), str(e))

# T5: HTTP 500 必抛错 (原样透传)
def boom(req, timeout=None):
    raise urllib.error.HTTPError("http://x", 500, "err", {}, io.BytesIO(b'{"message":""}'))
import urllib.request
orig = urllib.request.urlopen
urllib.request.urlopen = boom
try:
    P._stream_post("http://x", {"model": "glm-5.2"}, {}, 10)
    check("T5 http500 raises", False)
except RuntimeError as e:
    check("T5 http500 raises", "HTTP 500" in str(e), str(e))
finally:
    urllib.request.urlopen = orig

# T6: install 幂等 + stream 与非 stream 分流
class FakeCfg:
    api_key = "k"; base_url = "http://x"; timeout_seconds = 10
class FakeQB:
    _post_chat_completion = staticmethod(lambda payload, timeout, config: {"raw": payload.get("stream")})
    _chat_url = staticmethod(lambda cfg: "http://x")
fake = FakeQB()
P.install(fake, enabled=True)
P.install(fake, enabled=True)  # 幂等
check("T6 patched flag", getattr(fake, "_stream_patched", False) is True)
# non-stream 走原路
check("T6 nonstream passthrough", fake._post_chat_completion({"stream": False}, None, FakeCfg()) == {"raw": False})

# T7: install(enabled=False) 不改动
class FakeQB2:
    _post_chat_completion = staticmethod(lambda p, t, c: {"raw": True})
fake2 = FakeQB2()
P.install(fake2, enabled=False)
check("T7 disabled noop", not getattr(fake2, "_stream_patched", False))

npass = sum(1 for _, ok, _ in results if ok)
print(f"\n{npass}/{len(results)} PASS")
sys.exit(0 if npass == len(results) else 1)
