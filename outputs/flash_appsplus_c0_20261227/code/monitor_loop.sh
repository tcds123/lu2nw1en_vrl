#!/usr/bin/env bash
# Refresh MONITOR.html / RUN_STATUS.md every 60s (read-only). Independent of chat session.
cd /data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227 || exit 1
while true; do
  python3 code/monitor_page.py > /dev/null 2>&1 || true
  sleep 60
done
