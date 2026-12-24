#!/usr/bin/env python3
"""Run the Pro 2×2 only with an administrator-confirmed dedicated provider config."""
import argparse
import os
from pathlib import Path
import time
import urllib.request

import yaml

from diag_flash_native_thinking import NoRedirect, PROMPT, run_case

BASE_URL = "https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-pro/v1"
MODEL = "deepseek_v4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True,
                        help="Private YAML with providers.deepseek-v4-pro-dedicated")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        provider = yaml.safe_load(args.config.read_text(encoding="utf-8"))["providers"]["deepseek-v4-pro-dedicated"]
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        parser.error("cannot load dedicated Pro provider; no request sent")
    if (not isinstance(provider, dict) or str(provider.get("base_url", "")).rstrip("/") != BASE_URL
            or provider.get("model") != MODEL or any(
                not isinstance(provider.get(key), str) or not provider[key].strip()
                for key in ("api_key", "aigc_user", "authorization_ref"))):
        parser.error("dedicated route, model, Key, AIGC-USER and admin authorization reference required; no request sent")

    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    opener = urllib.request.build_opener(NoRedirect)
    for index, (label, thinking, stream) in enumerate((("A", True, False), ("B", False, False),
                                                       ("C", True, True), ("D", False, True))):
        if index:
            time.sleep(15)
        payload = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
                   "stream": stream, "chat_template_kwargs": {"thinking": thinking},
                   "temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
        result = run_case(opener, args.output / label, payload, provider["aigc_user"],
                          provider["api_key"], url=BASE_URL + "/chat/completions", save_http_error=True)
        status = result.get("http_status")
        if (status != 200 or result.get("transport_error") or result.get("parser_error")
                or result.get("parse_errors") != 0 or result.get("finish_reason") != "stop"
                or result.get("response_format") != ("sse" if stream else "json")
                or (stream and not result.get("done"))):
            raise SystemExit(f"Case {label}: HTTP {status} or incomplete response; stopped without retry. See metadata.json.")


if __name__ == "__main__":
    main()
