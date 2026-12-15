"""跨进程 RPD 协调: 每个 solver 请求前取一个全局配额 (目标模型服务端 RPD 是多进程共享的)。

服务端契约 (实证 2026-12): V3.2 单 key RPD 上限 (30/min 是 RPM; 日级限制按平台), 两部分并发
(S₀+Evolver 与 SkillOpt) 必须共享同一配额。本模块用文件锁 + 当日计数实现: 总计超过 RPD 时阻塞
(拒绝输入错), 而不是 4 字错误后当 0 分。

用法: 在 v3_thinking_common.install_v3_thinking 的 _post 前调用 Quota.take(); 或独立进程调用。
注意: 这是**保守**设计; 若不设 --rpd 则完全不限。
"""
from __future__ import annotations

import fcntl
import json
import os
import time


class Quota:
    def __init__(self, state_path: str, rpd: int | None):
        self.path = state_path
        self.rpd = rpd
        os.makedirs(os.path.dirname(state_path), exist_ok=True)

    def _read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def take(self):
        if not self.rpd:
            return
        while True:
            day = time.strftime("%Y-%m-%d")
            with open(self.path + ".lock", "a+") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                st = self._read()
                used = int(st.get(day, 0))
                if used < self.rpd:
                    st[day] = used + 1
                    tmp = self.path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(st, f)
                    os.replace(tmp, self.path)
                    fcntl.flock(lk, fcntl.LOCK_UN)
                    return
                fcntl.flock(lk, fcntl.LOCK_UN)
            # 本进程已超配额: 丢弃请求 (抛普通异常 → 上层 retry/计失败), 不阻塞全部 run。
            raise RuntimeError(f"V3_RPD quota exhausted ({self.rpd}/day)")


if __name__ == "__main__":
    q = Quota(os.environ.get("V3_RPD_STATE", "/data/zhuldz/v3_runs/rpd_state.json"), int(os.environ.get("V3_RPD", "0")) or None)
    q.take()
    print("ok")
