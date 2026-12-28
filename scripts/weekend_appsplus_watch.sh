#!/bin/bash
# 查看周末实验状态（只读）
cd /data/zhuldz/lunwen
cat outputs/weekend_20261226/appsplus/STATUS.md 2>/dev/null | head -12
echo ---
tail -3 outputs/weekend_20261226/appsplus/logs/controller.out 2>/dev/null
echo ---
for db in gate/journal.sqlite mini559/AR1/journal.sqlite mini241/AR1/journal.sqlite test1965/AR1/journal.sqlite test559rt/AR1r/journal.sqlite parent_control_1965/P/journal.sqlite parent_control_559rt/Pr/journal.sqlite verify241_parent/P/journal.sqlite; do
  [ -f outputs/weekend_20261226/appsplus/$db ] || continue
  echo -n "$db: "
  python3 -c "
import sqlite3,sys
try:
  con=sqlite3.connect('outputs/weekend_20261226/appsplus/$db')
  print(con.execute('select status,count(*) from calls group by status').fetchall())
except Exception as e: print(e)
"
done
