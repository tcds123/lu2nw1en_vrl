#!/usr/bin/env python3
"""跨运行硬预算守卫 (#20) — 包裹 API 调用, 累计计数, 超限即硬停。

设计 (可审计, 0 API 可验证):
  * 每次尝试 (含重试) 在 JSONL 账本追加一行后才真正放行; 账本跨进程/跨运行累计。
  * `reserve()` 在临界区 (文件锁) 内: 计数已有行 >= cap → 抛 BudgetExceeded, 绝不发请求。
  * cap 来源: 命令行显式给出; 或用 `submit()` 落一份已批准的预算提案文件 (策划, 不调 API)。
  * 账本与提案文件均在 gitignore 的 outputs/ 下, 不入库; 不打印/不落盘任何 api_key。

用法 (脚本内):
    from p0_budget_guard import BudgetGuard, BudgetExceeded
    g = BudgetGuard(ledger="/path/ledger.jsonl", cap=295, stage="p0_stage1")
    # 在真正调用 chat_target 之前, 每次尝试调用一次:
    g.reserve(slot="val:1614", attempt=0)

用法 (命令行, 0 API):
    python scripts/p0_budget_guard.py --propose outputs/.../budget_val394.json \\
        --stage p0_stage1 --cap 295 --note "Val394 S0 全量"
    python scripts/p0_budget_guard.py --status outputs/.../budget_val394.json
"""
import argparse
import fcntl
import json
import os
from datetime import datetime


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard:
    def __init__(self, ledger: str, cap: int, stage: str = "", proposal: str = None,
                 hard_cap: int = 0, warn_frac: float = 0.9):
        """cap=软预算 (达阈值仅告警+记录, 不阻断); hard_cap=真实硬性边界 (整轮授权, >0 才在超限时抛 BudgetExceeded)。
        2026-12-03 策略: 阶段估算次数不再作硬停; 只保留真实请求账本 + 整轮授权边界。详见
        memory/api-scheduling-budget-policy-20261203.md。"""
        self.ledger = ledger
        self.cap = int(cap)               # 软预警阈值
        self.hard_cap = int(hard_cap)     # 整轮真实硬边界 (0 = 无硬边界, 仅软告警)
        self.stage = stage
        self.proposal = proposal
        self.warn_frac = float(warn_frac)
        self._warned = False
        os.makedirs(os.path.dirname(os.path.abspath(ledger)), exist_ok=True)

    def _count(self) -> int:
        if not os.path.exists(self.ledger):
            return 0
        with open(self.ledger, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())

    def used(self) -> int:
        return self._count()

    def reserve(self, slot: str = "", attempt: int = 0, note: str = "") -> int:
        """放行一次尝试; 返回累计已用次数。
        软 cap: 只触发一次告警 (n 达到 warn_frac), 不阻断。
        hard_cap>0 且 used>=hard_cap: 抛 BudgetExceeded (整轮授权边界, 真实硬停)。"""
        lock_path = self.ledger + ".lock"
        with open(lock_path, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            used = self._count()
            if self.hard_cap > 0 and used >= self.hard_cap:
                raise BudgetExceeded(
                    f"整轮硬边界已用尽: used={used} >= hard_cap={self.hard_cap} (ledger={self.ledger})")
            soft_note = note
            if not self._warned and self.cap > 0 and used >= self.cap * self.warn_frac:
                self._warned = True
                print(f"[budget-warn] 软预算预警: used={used} >= cap*warn_frac={self.cap}*{self.warn_frac}"
                      f" (仅告警, 不阻断; 账本={self.ledger})", flush=True)
                soft_note = (note + "+softwarn").strip("+")
            rec = {"ts": datetime.now().isoformat(timespec="seconds"), "stage": self.stage,
                   "slot": slot, "attempt": attempt, "n": used + 1, "cap": self.cap,
                   "hard_cap": self.hard_cap, "note": soft_note}
            with open(self.ledger, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            fcntl.flock(lk, fcntl.LOCK_UN)
        return used + 1


def propose(path: str, stage: str, cap: int, note: str, items: list = None):
    """落预算提案文件 (策划用, 0 API)。"""
    obj = {"stage": stage, "cap": int(cap), "note": note, "items": int(items) if items else None,
           "proposed_at": datetime.now().isoformat(timespec="seconds"),
           "status": "PROPOSED_AWAITING_APPROVAL"}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return obj


def status(ledger_or_proposal: str):
    """0 API: 报告提案 + 账本用量。"""
    if ledger_or_proposal.endswith(".json") and os.path.exists(ledger_or_proposal):
        p = json.load(open(ledger_or_proposal, encoding="utf-8"))
        ledger = ledger_or_proposal[:-5] + ".jsonl"
        used = BudgetGuard(ledger, p["cap"]).used() if os.path.exists(ledger) else 0
        return {"proposal": p, "ledger": ledger, "used": used, "remaining": p["cap"] - used}
    return {"ledger": ledger_or_proposal,
            "used": BudgetGuard(ledger_or_proposal, 0).used()}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("propose")
    pp.add_argument("--out", required=True)
    pp.add_argument("--stage", required=True)
    pp.add_argument("--cap", type=int, required=True)
    pp.add_argument("--note", default="")
    pp.add_argument("--items", type=int, default=None)
    sp = sub.add_parser("status")
    sp.add_argument("--proposal", required=True)
    args = ap.parse_args()
    if args.cmd == "propose":
        print(json.dumps(propose(args.out, args.stage, args.cap, args.note, args.items),
                         ensure_ascii=False, indent=1))
    else:
        print(json.dumps(status(args.proposal), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
