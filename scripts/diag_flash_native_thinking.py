#!/usr/bin/env python3
"""Four direct HTTP calls to the documented company Flash endpoint; no retries."""
import argparse
import http.client
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

URL = "https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1/chat/completions"
PROMPT = "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
CHANNELS = ("reasoning_content", "reasoning", "reasoning_text", "content")


def state(obj, field):
    if field not in obj:
        return "missing"
    value = obj[field]
    if value is None:
        return "null"
    if isinstance(value, str):
        return "nonempty" if value else "empty"
    return "other_type"


def sse_data(raw):
    # SSE lines can be CRLF/LF/CR; do not split on Unicode separators inside text.
    pending = []
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    for line in text.split("\n")[:-1]:
        if not line:
            if pending:
                yield "\n".join(pending)
                pending.clear()
        elif line == "data" or line.startswith("data:"):
            pending.append(line.partition(":")[2].removeprefix(" "))


def parse(raw, streamed):
    meta = {"done": None, "finish_reason": None, "usage_state": "missing", "usage": None,
            "response_model": None, "response_id": None, "usage_id": None, "parse_errors": 0,
            "field_states": {key: {} for key in CHANNELS}}
    parts = {key: [] for key in CHANNELS}
    meta["done"] = False if streamed else None
    for data in sse_data(raw) if streamed else (raw,):
        if data == "[DONE]":
            meta["done"] = True
            break
        try:
            payload = json.loads(data)
        except (ValueError, UnicodeError):
            meta["parse_errors"] += 1
            continue
        if not isinstance(payload, dict) or "error" in payload:
            meta["parse_errors"] += 1
            continue
        if payload.get("model") is not None:
            meta["response_model"] = payload["model"]
        usage = payload.get("usage")
        if isinstance(usage, dict):
            meta.update(usage_state="object", usage=usage, usage_id=payload.get("id"))
        elif "usage" in payload and meta["usage_state"] == "missing":
            meta["usage_state"] = state(payload, "usage")
        for choice in payload.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            meta["response_id"] = payload.get("id") or meta["response_id"]
            if choice.get("finish_reason") is not None:
                meta["finish_reason"] = choice["finish_reason"]
            message = choice.get("delta" if streamed else "message") or {}
            for key in CHANNELS:
                status = state(message, key)
                counts = meta["field_states"][key]
                counts[status] = counts.get(status, 0) + 1
                if status == "nonempty":
                    parts[key].append(message[key])
    return meta, {key: "".join(values) for key, values in parts.items()}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_case(opener, output, body, account, key, *, url=URL, timeout=330, save_http_error=False):
    output.mkdir(mode=0o700)
    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    if account:
        headers["AIGC-USER"] = account
    write_json(output / "request.json", {"url": url, "method": "POST", "headers": {
        k: v if k == "Content-Type" else "[redacted]" for k, v in headers.items()}, "body": body})
    req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
    meta, raw, start = {"http_status": None, "transport_error": None}, bytearray(), time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as response:
            meta.update(http_status=response.status, content_type=response.headers.get("Content-Type"),
                        gateway_request_id=response.headers.get("X-Request-Id"))
            while chunk := response.read1(65536):
                raw.extend(chunk)
    except urllib.error.HTTPError as exc:
        meta.update(http_status=exc.code, content_type=exc.headers.get("Content-Type"),
                    gateway_request_id=exc.headers.get("X-Request-Id"))
        try:
            if save_http_error:
                # Error bodies can echo credentials; redact before writing any bytes.
                error_body = exc.read()
                if error_body:
                    from urllib.parse import quote, quote_plus
                    text = error_body.decode("utf-8", errors="replace")
                    variants = set()
                    for secret in (key, account):
                        if secret:
                            variants.update((secret, quote(secret, safe=""), quote_plus(secret, safe=""),
                                             json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]))
                    for variant in sorted(variants, key=len, reverse=True):
                        text = text.replace(variant, "[redacted]")
                    (output / "response.error.txt").write_text(text, encoding="utf-8")
        except (OSError, EOFError, http.client.HTTPException) as read_error:
            meta["error_body_read_error"] = type(read_error).__name__
        finally:
            exc.close()
    except (OSError, EOFError, http.client.HTTPException) as exc:
        if isinstance(exc, http.client.IncompleteRead):
            raw.extend(exc.partial)
        meta["transport_error"] = type(exc).__name__
    meta["elapsed_seconds"] = round(time.monotonic() - start, 3)
    if raw:
        # Preserve normal responses byte-for-byte unless an exact credential was echoed.
        for secret in (key, account):
            if secret:
                raw = raw.replace(secret.encode(), b"[redacted]")
        streamed = (meta.get("content_type") or "").split(";")[0].strip().lower() == "text/event-stream"
        streamed = streamed or raw.lstrip(b"\xef\xbb\xbf \r\n").startswith(b"data:")
        (output / ("response.sse" if streamed else "response.json")).write_bytes(raw)
        meta["response_format"] = "sse" if streamed else "json"
        try:
            parsed, channels = parse(bytes(raw), streamed)
        except (TypeError, AttributeError, UnicodeError) as exc:
            meta["parser_error"] = type(exc).__name__
        else:
            meta.update(parsed)
            (output / "reasoning.txt").write_text(channels["reasoning_content"], encoding="utf-8")
            (output / "answer.txt").write_text(channels["content"], encoding="utf-8")
            for alias in ("reasoning", "reasoning_text"):
                if channels[alias]:
                    (output / f"{alias}.alias.txt").write_text(channels[alias], encoding="utf-8")
    write_json(output / "metadata.json", meta)
    print(output.name, json.dumps({k: meta.get(k) for k in (
        "http_status", "transport_error", "done", "finish_reason", "elapsed_seconds")}), flush=True)
    return meta


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs/models_aimp_flash_newgw.local.yaml")
    args = parser.parse_args()
    prov = yaml.safe_load(args.config.read_text(encoding="utf-8"))["providers"]["deepseek-v4-flash"]
    if prov["base_url"].rstrip("/") + "/chat/completions" != URL:
        parser.error("config route is not the dedicated Flash endpoint")
    account = prov.get("aigc_user") or os.environ.get("QWEN_CHAT_AIGC_USER")
    if not account or not prov.get("api_key"):
        parser.error("dedicated Flash API key and AIGC-USER are required")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    opener = urllib.request.build_opener(NoRedirect)
    for label, effort, stream in (("A", "high", False), ("B", "none", False),
                                  ("C", "high", True), ("D", "none", True)):
        body = {"model": "deepseek_v4", "messages": [{"role": "user", "content": PROMPT}],
                "stream": stream, "reasoning_effort": effort,
                "temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
        meta = run_case(opener, args.output / label, body, account, prov["api_key"])
        if meta["http_status"] in (401, 403, 429) or (meta["http_status"] or 0) in range(300, 400):
            break


if __name__ == "__main__":
    main()
