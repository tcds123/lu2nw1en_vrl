#!/usr/bin/env python3
"""#196: 按 lint 清单从 skillopt Test cache 中删除污染 item 行 (带 .pre196.bak 备份)。

todo = items - cache, 故删行即"待重采"; cache 中保留的行从未被污染 (本 arm 无坏行)。不删调用日志
(append-only 审计)。用法: python rq3_purge_contam_cache.py <cache.json> <contam_list.json> [--apply]
"""
import json, sys, shutil
cache_p, list_p = sys.argv[1], sys.argv[2]
apply = "--apply" in sys.argv
cache = json.load(open(cache_p)); bad = set(json.load(open(list_p))["bad_items"])
rm = sorted(set(cache) & bad)
print(f"cache={len(cache)} bad_items={len(bad)} will_remove={len(rm)} will_keep={len(cache)-len(rm)}")
if not apply:
    print("dry-run; add --apply"); sys.exit(0)
shutil.copy(cache_p, cache_p + ".pre196.bak")
for k in rm: del cache[k]
json.dump(cache, open(cache_p, "w"), ensure_ascii=False)
print(f"purged -> cache now {len(cache)} (backup {cache_p}.pre196.bak)")
