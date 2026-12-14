#!/usr/bin/env python3
"""#196: 从调用日志检出"服务端注入长流"污染行 (ablated completion_tokens > THRESH)。

背景: Pro 路由 ~06:00Z 起对**转发 max_tokens 上限**的请求注入确定性重复填充流 (pt 40k 起、ct 100k~324k,
行数精确上限或 324769=2^16-63·…) → usage 被撑大但其限额锯齿使停止 token 落在 [...] 序列内的题不经
stop 位输出 → 答案为空。同题显式 mct=16384 实测 17s / 509 tok / finish=stop, latency 正常 → 非排队。
"堵住上限"是唯一杠杆, 故正式 Test 一律带 --max-tokens 16384。本脚本把日志中 ct>THRESH 的 item_id
判为污染 (该 arm cache 中对应行应删除后以修复后的 runner 重采), 输出清单到 _logs/contam_<arm>_<ts>.json。

用法: python rq3_contam_lint.py <calls.jsonl> [--thresh 100000]
"""
import json, sys, os, datetime
THRESH = 100000
if "--thresh" in sys.argv:
    THRESH = int(sys.argv[sys.argv.index("--thresh") + 1])
log = sys.argv[1]
rows = [json.loads(l) for l in open(log)]
bad = sorted({r["item_id"] for r in rows if (r.get("completion_tokens") or 0) > THRESH})
good_rows = [r for r in rows if (r.get("completion_tokens") or 0) <= THRESH]
# 守卫: "干净"过渡区不应越入注入区 (注入最低 ~100830)。干净行超过 100k 说明 THRESH 切错 → 报警。
over = [r for r in good_rows if (r.get("completion_tokens") or 0) > 99943]
if over:
    print(f"!! WARN: {len(over)} 行 ct 在 (99943, THRESH], 注入区可能已下移, 人工核查", file=sys.stderr)
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M")
out = os.path.join(os.path.dirname(log), "_logs", f"contam_{os.path.basename(log).replace('.jsonl','')}_{ts}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"thresh": THRESH, "n_bad_items": len(bad), "bad_items": bad}, open(out, "w"))
print(f"log rows={len(rows)} clean_rows={len(good_rows)} contaminated_items={len(bad)} -> {out}")
