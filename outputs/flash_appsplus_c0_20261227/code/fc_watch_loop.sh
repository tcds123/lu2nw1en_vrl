#!/usr/bin/env bash
# Lightweight watchdog loop: every 300s writes logs/watch.log (read-only snapshot). Survives independent of chat.
cd /data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227 || exit 1
while true; do
  python3 code/fc_watch.py > logs/watch.log.new 2>&1; mv logs/watch.log.new logs/watch.log
  sleep 300
done
