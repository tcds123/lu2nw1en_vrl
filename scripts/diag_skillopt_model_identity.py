#!/usr/bin/env python3
"""Single real SkillOpt Solver request; substitutes one synthetic item, not a response."""
import io
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from diag_flash_native_thinking import NoRedirect, parse, write_json
import v3_thinking_launch as launch


class ProbeComplete(Exception):
    pass


def main(output):
    expected_model = "/model/DeepSeek-V3.2"
    expected_url = "https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1/chat/completions"
    os.umask(0o077)
    output.mkdir(mode=0o700)
    # Let the launcher configure the backend before importing the rollout adapter.
    build_train_args = launch.skillopt_train_args
    attempts = 0
    rollout = None
    opener = urllib.request.build_opener(NoRedirect)

    def tap(req, timeout=None):
        nonlocal attempts
        if attempts:
            raise RuntimeError("diagnostic HTTP budget exhausted")
        body = json.loads(req.data)
        if (req.full_url != expected_url or req.get_method() != "POST" or
                body.get("model") != expected_model or body.get("reasoning_effort") != "high"):
            raise RuntimeError("unexpected route, model, or Thinking field; blocked before network")
        attempts += 1
        write_json(output / "request.json", {"url": req.full_url, "method": req.get_method(),
                    "headers": {k: v if k.lower() == "content-type" else "[redacted]"
                                for k, v in req.header_items()}, "body": body})
        try:
            with opener.open(req, timeout=min(timeout or 120, 120)) as response:
                raw = response.read()
                meta = {"http_status": response.status, "request_id_header": response.headers.get("X-Request-Id"),
                        "content_type": response.headers.get("Content-Type")}
        except urllib.error.HTTPError as exc:
            write_json(output / "metadata.json", {"http_status": exc.code,
                       "request_id_header": exc.headers.get("X-Request-Id")})
            exc.close()
            raise RuntimeError(f"HTTP {exc.code}") from None
        except (OSError, EOFError) as exc:
            write_json(output / "metadata.json", {"http_status": None, "transport_error": type(exc).__name__})
            raise
        write_json(output / "metadata.json", meta)
        # Replay the exact network bytes to the real backend parser; archive only redacted bytes.
        public = raw
        for name, value in req.header_items():
            if name.lower() in {"authorization", "aigc-user"} and value:
                secret = value.removeprefix("Bearer ")
                if secret:
                    public = public.replace(secret.encode(), b"[redacted]")
        is_sse = "text/event-stream" in (meta["content_type"] or "") or public.lstrip().startswith(b"data:")
        (output / ("response.sse" if is_sse else "response.json")).write_bytes(public)
        evidence, channels = parse(public, is_sse)
        write_json(output / "metadata.json", meta | evidence)
        (output / "reasoning.txt").write_text(channels["reasoning_content"], encoding="utf-8")
        (output / "answer.txt").write_text(channels["content"], encoding="utf-8")
        return io.BytesIO(raw)

    def single_rollout(self, _items, skill, out_dir, **kwargs):
        if not skill.strip():
            raise RuntimeError("initial skill missing; blocked before network")
        choices = [{"label": "A", "text": "15/28"}, {"label": "B", "text": "1/2"}]
        items = [{"id": "identity_control", "question": "A bag contains five red balls and three blue balls. "
                  "Draw three without replacement. What is the probability of exactly two red balls?",
                  "choices": choices, "correct_choice": choices[0]}]
        results = rollout(self, items, skill, out_dir, **kwargs)
        write_json(output / "rollout.json", results)
        raise ProbeComplete

    def install_rollout_guard(*args):
        nonlocal rollout
        from skillopt.envs.livemathematicianbench.adapter import LiveMathematicianBenchAdapter
        rollout = LiveMathematicianBenchAdapter.rollout
        LiveMathematicianBenchAdapter.rollout = single_rollout
        return build_train_args(*args)

    launch.skillopt_train_args = install_rollout_guard
    urllib.request.urlopen = tap
    sys.argv = [launch.__file__, "--arm", "skillopt", "--out", str(output / "trainer"),
                "--model", "deepseek-v3.2", "--sel_env_num", "1", "--target-max", "8192"]
    try:
        launch.main()
    except ProbeComplete:
        pass
    if attempts != 1:
        raise SystemExit("no HTTP request was attempted")
    meta = json.loads((output / "metadata.json").read_text())
    if (meta.get("http_status") != 200 or meta.get("finish_reason") != "stop" or
            not meta.get("field_states", {}).get("reasoning_content", {}).get("nonempty")):
        raise SystemExit("HTTP/Thinking acceptance not met; inspect saved evidence")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
