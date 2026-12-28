#!/usr/bin/env python3 -I
"""极简 yaml provider 读取器 (避免 venv 的 yaml 污染 sys.path)."""
import re

def load_provider(path, provider_name):
    txt = open(path, encoding="utf-8").read()
    # 定位 providers: 块
    i = txt.find("providers:")
    if i < 0:
        raise ValueError("no providers: block")
    body = txt[i:]
    # 定位具体 provider 块 (2空格缩进 key)
    key = "  " + provider_name + ":"
    j = body.find(key)
    if j < 0:
        raise ValueError("no provider " + provider_name)
    rest = body[j + len(key):]
    # 截断到下一个同级 provider (以 "  [^ ]" 开头) 或文件尾
    lines = rest.split("\n")
    out = []
    for ln in lines[1:]:  # 跳过 provider 名行
        if re.match(r"^  [A-Za-z][^ ]*:", ln) or re.match(r"^  #", ln):
            break
        out.append(ln)
    block = "\n".join(out)
    cfg = {}
    for ln in block.split("\n"):
        ln = ln.rstrip()
        if not ln.strip() or ln.strip().startswith("#"):
            continue
        m = re.match(r"^(\s+)([\w_]+):\s*(.*)$", ln)
        if not m:
            continue
        indent, k, v = m.groups()
        v = v.strip()
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1]
        cfg[k] = v
    return cfg
