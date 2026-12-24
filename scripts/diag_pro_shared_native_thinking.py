#!/usr/bin/env python3
"""One-shot: does the DeepSeek-V4-Pro *shared gateway* (llm-openai-api) return a
server-side independent reasoning field when chat_template_kwargs.thinking=true?

Single non-streaming request, no retries, no Skill. Reuses run_case from the
Flash diagnostic so the evidence layout matches the manual (request.json /
response.json / reasoning.txt / answer.txt / metadata.json).

Usage:
  python scripts/diag_pro_shared_native_thinking.py <output_dir> [--aigc-user <MIP>]
"""
import argparse
import os
import urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find sibling helper
import yaml

from diag_flash_native_thinking import NoRedirect, run_case

SHARED_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api/chat/completions"
MODEL = "deepseek-v4-pro"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parents[1]
        / "configs/models_aimp_flash_newgw.local.yaml",
        help="YAML holding the shared-gateway Pro api_key (providers.deepseek-v4-pro).")
    parser.add_argument(
        "--aigc-user", default=os.environ.get("PRO_SHARED_AIGC_USER"),
        help="AIGC-USER (MIP account). Default env PRO_SHARED_AIGC_USER.")
    args = parser.parse_args()

    prov = yaml.safe_load(args.config.read_text(encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    api_key = prov.get("api_key")
    if not api_key:
        parser.error("shared-gateway Pro api_key missing from config")
    aigc_user = (args.aigc_user or "").strip()
    if not aigc_user:
        parser.error("AIGC-USER required (pass --aigc-user or set PRO_SHARED_AIGC_USER)")

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content":
            "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"}],
        "stream": False,
        "max_tokens": 8192,
        "chat_template_kwargs": {"thinking": True},
    }

    os.umask(0o077)
    opener = urllib.request.build_opener(NoRedirect)
    run_case(opener, args.output, body, aigc_user, api_key,
             url=SHARED_URL, save_http_error=True)


if __name__ == "__main__":
    main()
