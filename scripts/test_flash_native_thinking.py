"""Offline regression tests: python -m unittest discover -s scripts -p test_flash_native_thinking.py."""
from contextlib import redirect_stdout
import io
import json
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from diag_flash_native_thinking import parse
from xmodel_skillopt_patch_stream import install_stream_patch


def event(payload):
    return b"data: " + json.dumps(payload).encode() + b"\r\n\r\n"


REASON = (b'data: {"id":"answer-id",\r\n'
          b'data: "choices":[{"index":0,"delta":{"reasoning_content":"not an answer"}}]}\r\n\r\n')
FINISH = event({"id": "answer-id", "choices": [{"delta": {"content": ""}, "finish_reason": "length"}]})
USAGE = event({"id": "usage-id", "choices": [], "usage": {"reasoning_tokens": 0}})
DONE = b"data: [DONE]\r\n\r\n"


class ParserTests(unittest.TestCase):
    def test_nonstream_field_states(self):
        for message, expected in (({}, "missing"), ({"reasoning_content": None}, "null"),
                                  ({"reasoning_content": ""}, "empty"),
                                  ({"reasoning_content": "real"}, "nonempty")):
            with self.subTest(expected=expected):
                meta, channels = parse(json.dumps({"choices": [{"message": message}]}).encode(), False)
                self.assertEqual(meta["field_states"]["reasoning_content"], {expected: 1})
                self.assertEqual(meta["usage_state"], "missing")
                self.assertEqual(channels["reasoning_content"], message.get("reasoning_content") or "")

    def test_sse_usage_independent_of_choices_and_id(self):
        meta, channels = parse(REASON + FINISH + USAGE + DONE, True)
        self.assertEqual(meta["response_id"], "answer-id")
        self.assertEqual(meta["usage_id"], "usage-id")
        self.assertEqual(meta["usage"]["reasoning_tokens"], 0)
        self.assertEqual(meta["finish_reason"], "length")
        self.assertTrue(meta["done"])
        self.assertEqual(channels["reasoning_content"], "not an answer")
        self.assertEqual(channels["content"], "")
        self.assertEqual(meta["parse_errors"], 0)

    def test_sse_incomplete_event(self):
        meta, _ = parse(REASON + b'data: {"choices":', True)
        self.assertFalse(meta["done"])
        self.assertIsNone(meta["finish_reason"])

    def call_stream_patch(self, raw):
        skillopt = ModuleType("skillopt")
        model = ModuleType("skillopt.model")
        qb = ModuleType("skillopt.model.qwen_backend")
        model.qwen_backend = qb
        qb._chat_url = lambda _: "https://example.invalid/v1/chat/completions"
        with patch.dict(sys.modules, {"skillopt": skillopt, "skillopt.model": model, qb.__name__: qb}), \
             patch("urllib.request.urlopen", return_value=io.BytesIO(raw)), redirect_stdout(io.StringIO()):
            install_stream_patch()
            return qb._post_chat_completion({"stream": False}, 1, SimpleNamespace(api_key=None))

    def test_skillopt_truncation_does_not_promote_reasoning(self):
        result = self.call_stream_patch(REASON + FINISH + USAGE + DONE)
        choice = result["choices"][0]
        self.assertEqual(choice["message"]["content"], "")
        self.assertEqual(choice["message"]["reasoning_content"], "not an answer")
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(result["usage"]["reasoning_tokens"], 0)
        self.assertEqual(result["_usage_id"], "usage-id")
        self.assertTrue(result["_stream_done"])

    def test_skillopt_disconnect_is_not_stop_or_length(self):
        with self.assertRaisesRegex(RuntimeError, "terminal event"):
            self.call_stream_patch(REASON)
        result = self.call_stream_patch(REASON + DONE)
        self.assertIsNone(result["choices"][0]["finish_reason"])


if __name__ == "__main__":
    unittest.main()
