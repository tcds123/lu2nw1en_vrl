#!/usr/bin/env python3
"""Explore how to reliably enable DeepSeek-V4-Pro native Thinking on the
shared gateway (llm-openai-api). Runs a prioritized candidate list, stops at
the first response with a NON-EMPTY server-side reasoning field, then the
caller re-runs that exact config once to confirm reproducibility.

Single model (deepseek-v4-pro), shared URL, no Skill, simple math prompt.
Reuses diag_flash_native_thinking.run_case so evidence layout matches the manual.

Candidate order (by evidence weight, NOT blind grid search):
  A  top-level reasoning_effort=high            (Flash-verified; same deepseek_v4 echo)
  B  top-level reasoning_effort=high, stream    (in case non-stream drops the field)
  C  reasoning_effort=high + nested thinking=true (both, isolation)
  D  top-level thinking=true only               (o1-style top-level boolean probe)
  E  nested chat_template_kwargs.thinking=true, stream  (prior config + streaming)

Usage:
  python scripts/diag_pro_thinking_explore.py <out_root> --aigc-user <MIP> [--only A]
  # reproducibility re-check of a found config:
  python scripts/diag_pro_thinking_explore.py <out_root> --aigc-user <MIP> --only <LABEL>
"""
import argparse
import os
import urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml

from diag_flash_native_thinking import NoRedirect, run_case

SHARED_URL = "https://aimpapi.midea.com/t-aigc/llm-openai-api/chat/completions"
MODEL = "deepseek-v4-pro"
PROMPT = "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"


def build_body(cand):
    base = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 1.0, "top_p": 1.0, "max_tokens": cand.get("max_tokens", 8192),
            "stream": cand["stream"]}
    if "reasoning_effort" in cand:
        base["reasoning_effort"] = cand["reasoning_effort"]
    if cand.get("top_thinking") is not None:
        base["thinking"] = cand["top_thinking"]
    if cand.get("nested_thinking") is not None:
        base["chat_template_kwargs"] = {"thinking": cand["nested_thinking"]}
    if cand["stream"]:
        base["stream_options"] = {"include_usage": True}
    return base


# Each candidate: label, params, why.
CANDIDATES = [
    {"label": "A", "reasoning_effort": "high", "stream": False,
     "why": "top-level reasoning_effort=high (Flash-verified switch; Pro echoes deepseek_v4)"},
    {"label": "B", "reasoning_effort": "high", "stream": True,
     "why": "same as A but streaming (some gateways only surface reasoning in SSE deltas)"},
    {"label": "C", "reasoning_effort": "high", "stream": False, "nested_thinking": True,
     "why": "top-level reasoning_effort + nested thinking=true (both switches)"},
    {"label": "D", "top_thinking": True, "stream": False,
     "why": "top-level boolean thinking=true (o1-style top-level probe, no nested wrapper)"},
    {"label": "E", "nested_thinking": True, "stream": True,
     "why": "nested thinking=true + streaming (prior config, now with streaming)"},
]


def reasoning_present(meta):
    """True if any server-side independent reasoning field is non-empty."""
    fs = meta.get("field_states", {})
    rc = fs.get("reasoning_content", {})
    r = fs.get("reasoning", {})
    rt = fs.get("reasoning_text", {})
    if rc.get("nonempty", 0) > 0 or r.get("nonempty", 0) > 0 or rt.get("nonempty", 0) > 0:
        return True
    return False


def run_one(opener, out, cand, api_key, aigc_user, *, sleep=15):
    import time
    body = build_body(cand)
    case_out = out / cand["label"]
    meta = run_case(opener, case_out, body, aigc_user, api_key,
                    url=SHARED_URL, save_http_error=True)
    # write a small note recording intent
    (case_out / "intent.txt").write_text(
        f"label={cand['label']}\nwhy={cand['why']}\nreasoning_present={reasoning_present(meta)}\n",
        encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1]
                        / "configs/models_aimp_flash_newgw.local.yaml")
    parser.add_argument("--aigc-user", default=os.environ.get("PRO_SHARED_AIGC_USER"))
    parser.add_argument("--only", default=None,
                        help="run only this candidate label (e.g. A); skip ordering/stop logic")
    parser.add_argument("--sleep", type=int, default=15)
    args = parser.parse_args()

    prov = yaml.safe_load(args.config.read_text(encoding="utf-8"))["providers"]["deepseek-v4-pro"]
    api_key = prov.get("api_key")
    if not api_key:
        parser.error("shared-gateway Pro api_key missing from config")
    aigc_user = (args.aigc_user or "").strip()
    if not aigc_user:
        parser.error("AIGC-USER required (pass --aigc-user or set PRO_SHARED_AIGC_USER)")

    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    opener = urllib.request.build_opener(NoRedirect)

    cands = CANDIDATES
    if args.only:
        cands = [c for c in CANDIDATES if c["label"] == args.only]
        if not cands:
            parser.error(f"no candidate labeled {args.only}; choose from "
                         + ",".join(c["label"] for c in CANDIDATES))

    import time
    found = None
    for i, cand in enumerate(cands):
        if i:
            time.sleep(args.sleep)
        print(f"=== candidate {cand['label']}: {cand['why']}", flush=True)
        meta = run_one(opener, args.output, cand, api_key, aigc_user, sleep=args.sleep)
        status = meta.get("http_status")
        # Stop conditions: success with reasoning present, or hard auth/route error.
        if reasoning_present(meta):
            print(f"*** candidate {cand['label']} has NON-EMPTY reasoning field — STOPPING ***",
                  flush=True)
            found = cand
            break
        if status in (401, 403):
            print(f"candidate {cand['label']} -> HTTP {status} (auth); aborting exploration",
                  flush=True)
            break
        print(f"candidate {cand['label']} -> HTTP {status}, reasoning empty/absent; continue",
              flush=True)

    summary = {
        "candidates_run": [c["label"] for c in cands[: (cands.index(found) + 1) if found else len(cands)]],
        "found": found["label"] if found else None,
        "message": ("non-empty server reasoning field obtained — re-run with --only "
                    f"{found['label']} to confirm reproducibility") if found
                   else "no candidate produced a server-side independent reasoning field",
    }
    (args.output / "summary.json").write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", summary, flush=True)


if __name__ == "__main__":
    main()
