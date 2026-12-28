"""GLM-5.2 (aimp-glm) 输出解析补丁 — 2026-12-28.

实证 (glm_smoke probe, outputs/.../glm_smoke_20261228/probe.log):
  * GLM 端点可达 (200, 2.2s), 模型身份 glm-5.2, usage 完整。
  * thinking OFF (chat_template_kwargs.thinking=false, QWEN_CHAT_ENABLE_THINKING=false) 生效:
    简单题 → content 含答案, reasoning_content="" (正常)。
  * 但 LiveMathBench 长 prompt (system 1507c + user 3621c) + thinking OFF + separate_reasoning=true
    时, GLM 部署把**全部输出路由到 reasoning_content 通道, content 为空** (finish_reason=length)。
  * 若 run_one 取 _msg.content 作 response → 空串 → 答案提取失败 → 0 分 (317/318 异常根因)。

补丁只改**输出解析层**: 当 content 为空但 reasoning_content 非空时, 把 reasoning_content 回填
到 content, 使答案提取与评分能拿到模型实际输出。不改模型/温度/预算/thinking/解码, 公平口径不变。
不注入 thinking 字段 (thinking OFF 零回归)。

与 flash_thinking_patch 的区别:
  * Flash 补丁改传输层 (强制流式 + thinking.type 注入) — Flash 部署非流式不出结果。
  * GLM 补丁只改解析层 (content 回填) — GLM 部署非流式正常出结果, 但输出路由异常。

安装: install_glm_parse_patch(qwen_backend), 须在任何真实调用前。幂等。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def install_glm_parse_patch(qb) -> None:
    """Monkey-patch qb._post_chat_completion 以回填 content ← reasoning_content (当 content 为空).

    仅在 GLM 路由 (QWEN_CHAT_API=aimp 且 model 含 glm) 下生效, 避免影响 Flash/Pro/V3.2。
    幂等。
    """
    if getattr(qb, "_glm_parse_patch_installed", False):
        return

    _api = os.environ.get("QWEN_CHAT_API", "").lower()
    _model = os.environ.get("QWEN_CHAT_MODEL", "").lower()
    _is_glm = ("glm" in _model) or ("aimp-glm" in os.environ.get("QWEN_CHAT_BASE_URL", "").lower())
    if not _is_glm:
        # 非 GLM 路由: 不装补丁, 零回归
        qb._glm_parse_patch_installed = True
        return

    _orig_post = qb._post_chat_completion

    def _patched_post(payload, timeout, config):
        out = _orig_post(payload, timeout, config)
        if not isinstance(out, dict):
            return out
        try:
            choices = out.get("choices") or []
            for ch in choices:
                msg = ch.get("message") or {}
                content = msg.get("content") or ""
                rc = msg.get("reasoning_content") or ""
                # 关键: content 为空但 reasoning_content 非空 → 回填, 使答案提取能拿到输出
                if (not content) and rc:
                    msg["content"] = rc
                    # 保留 reasoning_content 不删 (trace/诊断仍可访问)
                    ch["message"] = msg
        except Exception:
            pass
        return out

    qb._post_chat_completion = _patched_post
    qb._glm_parse_patch_installed = True
    print("[glm-parse-patch] installed (content<-reasoning_content fallback for empty content)", flush=True)
