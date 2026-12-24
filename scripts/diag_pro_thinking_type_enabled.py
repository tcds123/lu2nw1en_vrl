#!/usr/bin/env python3
"""Confirm DeepSeek-V4-Pro native Thinking on the shared gateway using the
Flash-verified switch: top-level `thinking: {"type": "enabled"}` + streaming.

Evidence (docs/flash_thinking_verified_20261214.md, same deepseek_v4 deployment):
  - ON switch = top-level thinking.type object (NOT boolean, NOT nested, NOT reasoning_effort)
  - reasoning_effort / chat_template_kwargs.* are SILENTLY IGNORED on deepseek_v4
  - streaming is REQUIRED (non-streaming "does not return results" on deepseek_v4)
  - reasoning burns 9k-15k tokens, so a 8192 budget can TRUNCATE reasoning -> use 32768

Candidates (each isolated, one switch change at a time):
  F  streaming + thinking:{type:enabled}           <- predicted ON (Flash-verified)
  G  non-stream + thinking:{type:enabled}           <- test "must stream" on Pro
  H  streaming + thinking:{type:disabled}           <- OFF control (should yield empty)
  I  streaming + no thinking field                  <- DEFAULT control
  J  streaming + thinking:{type:enabled} + reasoning_effort:high  <- combo (extra, optional)

Stops at first non-empty reasoning field, then caller re-runs F alone to confirm.

Usage:
  python scripts/diag_pro_thinking_type_enabled.py <out_root> --aigc-user <MIP>
  python scripts/diag_pro_thinking_type_enabled.py <out_root> --aigc-user <MIP> --only F
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml

from diag_flash_native_thinking import NoRedirect, run_case

SHARED_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api/chat/completions"
MODEL = "deepseek-v4-pro"
PROMPT = "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
# Reasoning burns 9k-15k tok on deepseek_v4; 8192 can truncate the reasoning itself.
MAX_TOKENS = 32768


def build_body(c):
    b = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
         "stream": c["stream"], "temperature": 1.0, "top_p": 1.0, "max_tokens": MAX_TOKENS}
    if "thinking_type" in c:
        b["thinking"] = {"type": c["thinking_type"]}
    if c["stream"]:
        b["stream_options"] = {"include_usage": True}
    if c.get("reasoning_effort"):
        b["reasoning_effort"] = c["reasoning_effort"]
    return b


CANDIDATES = [
    {"label": "F", "stream": True,  "thinking_type": "enabled",
     "why": "streaming + thinking:{type:enabled} — Flash-verified ON switch on deepseek_v4"},
    {"label": "G", "stream": False, "thinking_type": "enabled",
     "why": "non-stream + thinking:{type:enabled} — test whether Pro also needs streaming"},
    {"label": "H", "stream": True,  "thinking_type": "disabled",
     "why": "streaming + thinking:{type:disabled} — OFF control (expect empty reasoning)"},
    {"label": "I", "stream": True,  "thinking_type": None,
     "why": "streaming + no thinking field — DEFAULT control"},
]


def reasoning_present(meta):
    fs = meta.get("field_states", {})
    return (fs.get("reasoning_content", {}).get("nonempty", 0) > 0
            or fs.get("reasoning", {}).get("nonempty", 0) > 0
            or fs.get("reasoning_text", {}).get("nonempty", 0) > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--config", type=Path,
                    default=Path(__file__).resolve().parents[1]
                    / "configs/models_aimp_flash_newgw.local.yaml")
    ap.add_argument("--aigc-user", default=os.environ.get("PRO_SHARED_AIGC_USER"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--sleep", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=600,
                    help="read timeout seconds; deepseek_v4 reasoning can take 120-330s")
    args = ap.parse_args()

    prov = yaml.safe_load(args.config.read_text(encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    api_key = prov.get("api_key")
    if not api_key:
        ap.error("shared-gateway Pro api_key missing from config")
    aigc_user = (args.aigc_user or "").strip()
    if not aigc_user:
        ap.error("AIGC-USER required (pass --aigc-user or set PRO_SHARED_AIGC_USER)")

    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    opener = urllib.request.build_opener(NoRedirect)
    cands = CANDIDATES
    if args.only:
        cands = [c for c in CANDIDATES if c["label"] == args.only]
        if not cands:
            ap.error(f"no candidate {args.only}; choose from " + ",".join(c["label"] for c in CANDIDATES))

    found = None
    for i, c in enumerate(cands):
        if i:
            time.sleep(args.sleep)
        body = build_body(c)
        print(f"=== candidate {c['label']}: {c['why']} (max_tokens={MAX_TOKENS}, timeout={args.timeout})",
              flush=True)
        meta = run_case(opener, args.output / c["label"], body, aigc_user, api_key,
                        url=SHARED_URL, save_http_error=True, timeout=args.timeout)
        (args.output / c["label"] / "intent.txt").write_text(
            f"label={c['label']}\nwhy={c['why']}\nmax_tokens={MAX_TOKENS}\n"
            f"reasoning_present={reasoning_present(meta)}\n", encoding="utf-8")
        rp = reasoning_present(meta)
        st = meta.get("http_status")
        print(f"candidate {c['label']} -> HTTP {st}, reasoning_present={rp}, "
              f"finish={meta.get('finish_reason')}, done={meta.get('done')}, "
              f"elapsed={meta.get('elapsed_seconds')}s", flush=True)
        if rp:
            print(f"*** {c['label']} NON-EMPTY reasoning — STOPPING ***", flush=True)
            found = c
            break
        if st in (401, 403):
            print(f"{c['label']} -> HTTP {st} (auth); aborting", flush=True)
            break

    summary = {"candidates_run": [c["label"] for c in cands[: (cands.index(found)+1) if found else len(cands)]],
               "found": found["label"] if found else None,
               "max_tokens": MAX_TOKENS,
               "message": (f"non-empty reasoning on {found['label']} — re-run --only {found['label']} to confirm")
                          if found else "no candidate produced a server-side reasoning field"}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print("SUMMARY:", summary, flush=True)


if __name__ == "__main__":
    main()
