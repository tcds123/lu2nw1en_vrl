"""V3 Thinking 三臂共用配置/记录层 (2026-12-15).

设计约束 (用户 2026-12-15):
  - 三臂 (S₀ / Evolver / SkillOpt) 同一目标 Solver 配置、同一正式评估协议。
  - 目标 Solver = V3.2 reasoning_effort=high, max_tokens=32768, temperature=0.7 (协议原值)。
  - Optimizer 独立配置 (显式决定, 默认默认; 见 v3_thinking_launch.py 默认值)。
  - **每个 solver 请求都落盘完整记录** (reasoning_content 全文、content、finish、usage、耗时、skill hash)。
    solver 请求全量记录; optimizer 请求按 commit_optimizer 概率记录 (可选全记)。
  - RPD 跨进程协调 (V3_RPD_STATE 文件锁), 避免 4 强错误被当 0 分。

只作用于显式 install 的进程。包装 _post_chat_completion 最外层; 不改任何全局 env。
"""
from __future__ import annotations

import hashlib
import json
import re
import os
import random
import threading
import time

SKILL_SENTINELS = ("## Skill\n", "## skill\n", "<skill>", "## Current Skill")

_rpd_guard_installed = False
_stage_local = threading.local()


def stage_scope(name: str):
    """上下文管理器: 设置当前线程的 stage 名 (记录进 requests.jsonl)。"""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        stack = getattr(_stage_local, "stack", None)
        if stack is None:
            stack = _stage_local.stack = []
        stack.append(name)
        try:
            yield
        finally:
            stack.pop()
    return _cm()


def current_stage() -> str:
    stack = getattr(_stage_local, "stack", None) or []
    return stack[-1] if stack else ""


class RpdGuard:
    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)


def install_rpd_guard(qwen_backend, interval_s):
    """进程内节奏控制 (所有路径, 包括非 _post 路径)。幂等。"""
    global _rpd_guard_installed
    if _rpd_guard_installed or not interval_s or interval_s <= 0:
        return
    orig = qwen_backend._post_chat_completion
    g = RpdGuard(interval_s)

    def _post(payload, timeout, config):
        g.wait()
        return orig(payload, timeout, config)

    qwen_backend._post_chat_completion = _post
    _rpd_guard_installed = True


_MD5_RE = re.compile(r"^[0-9a-f]{10}$")


def _skill_hash(messages):
    """skill 文本哈希, 与 evolver md5(skill_content)[:10] 同口径; 同时兼容历史 md5 的 8-char 前缀。
    取 system 消息 '## Skill\n' 之后、'## Task Format' 之前的内容 (skill 正文)。"""
    for msg in messages or []:
        if msg.get("role") != "system":
            continue
        c = msg.get("content") or ""
        if not isinstance(c, str):
            continue
        body = None
        for sent in SKILL_SENTINELS:
            if sent in c:
                body = c.split(sent, 1)[1]
                break
        if body is None:
            idx = c.find("## Task Format")
            if idx > 0:
                body = c[:idx]
            else:
                continue
        b = body
        cut = b.find("\n## Task Format")
        if cut >= 0:
            b = b[:cut]
        return hashlib.md5(b.strip().encode("utf-8")).hexdigest()[:10]
    return ""


def install_recorder(qwen_backend, *, log_path, commit_optimizer=None, tag=""):
    """在最外层包装 _post_chat_completion, 记录 solver 请求 (全量) 与 optimizer 请求 (可选概率)。

    commit_optimizer: None=全记; float 概率记录 (rollout); 0=不记。
    返回 state dict; 结束时调用 write_summary(state)。
    """
    stats = {"n_target": 0, "n_optimizer": 0, "n_error": 0, "n_truncated": 0, "ct_total": 0,
             "reason_chars_total": 0, "by_stage": {}}
    lock = threading.Lock()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fh = open(log_path, "a", encoding="utf-8", buffering=1)
    orig = qwen_backend._post_chat_completion

    def _post(payload, timeout, config):
        t0 = time.time()
        try:
            out = orig(payload, timeout, config)
        except Exception as e:  # noqa: BLE001
            with lock:
                stats["n_error"] += 1
            raise
        el = round(time.time() - t0, 1)
        try:
            is_t = config is qwen_backend.TARGET_CONFIG
            role = "solver" if is_t else "optimizer"
            ch = (out.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = out.get("usage") or {}
            ct = usage.get("completion_tokens")
            with lock:
                stats["n_target" if is_t else "n_optimizer"] += 1
                stats["ct_total"] += int(ct or 0)
                stats["reason_chars_total"] += len(reason)
                if ch.get("finish_reason") == "length":
                    stats["n_truncated"] += 1
            keep = is_t or commit_optimizer is None or random.random() < commit_optimizer
            if keep:
                fh.write(json.dumps({
                    "tag": tag, "role": role, "stage": current_stage(), "elapsed": el,
                    "finish": ch.get("finish_reason"), "usage": usage, "ct": ct,
                    "reason_chars": len(reason), "content": msg.get("content") or "", "reason": reason,
                    "skill_hash": _skill_hash(payload.get("messages")),
                    "thinking_fields": {k: payload[k] for k in ("reasoning_effort", "thinking", "chat_template_kwargs") if k in payload},
                    "model": payload.get("model"),
                }, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass
        return out

    qwen_backend._post_chat_completion = _post
    return {"stats": stats, "fh": fh, "path": log_path}


def install_skill_write_capture(pattern, *, tag=""):
    """捕获 SkillOpt 写入的每版 skill 全文。pattern 用 {step} 占位 (step 从 1 递增)。

    包装 chat_optimizer / chat_optimizer_messages: 每次 optimizer 调用返回后尝试读文件,
    文件存在且内容变化即收录 (缺失时等下一次调用再试)。返回 state, 结束时 write_skill_captures。
    """
    import threading as _thr
    import time as _t
    from skillopt.model import qwen_backend as qb
    lock = _thr.Lock()
    cap, seen = [], set()
    n_calls = {"n": 0}

    def _try(step_max=6):
        for st in range(1, step_max + 1):
            fp = pattern.format(step=st)
            try:
                txt = open(fp, encoding="utf-8").read().strip()
            except FileNotFoundError:
                continue
            with lock:
                if txt and txt not in seen:
                    seen.add(txt)
                    cap.append({"file": fp, "text": txt})

    def _mk(fn):
        def _wrapped(*a, **kw):
            out = fn(*a, **kw)
            n_calls["n"] += 1
            _try()
            return out
        return _wrapped

    for name in ("chat_optimizer", "chat_optimizer_messages"):
        fn = getattr(qb, name, None)
        if fn is not None:
            setattr(qb, name, _mk(fn))
    return {"cap": cap, "try": _try}

def stage_of(payload):
    # backend 不把 stage 写进 payload; 留空, 需要时由 caller 在 out 外补 (尽力而为)
    return ""


def write_summary(state, extra=None):
    st = dict(state["stats"])
    st.update(extra or {})
    try:
        state["fh"].close()
    except Exception:  # noqa: BLE001
        pass
    p = state["path"] + ".summary.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    return st


def write_skill_captures(cap_list, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cap_list, f, ensure_ascii=False, indent=1)
    return len(cap_list)
