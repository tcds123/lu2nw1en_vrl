# Flash APPS-Plus C0 — RUN_STATUS (2026-12-28T10:32:27Z)

- Controller: pid=81847 alive=True phase=**s0** state=running
- Quota: requests **1025** / 18000 | tokens **3,757,004** / 150,000,000 | elapsed 2.01h / 48h (left 46.0h) | rate 8.5 req/min
- T0 (first real request): 2026-12-28T08:32:07Z; deadline: 2026-12-30T08:32:07Z
- s0_train: {"n": 785, "n_ok": 785, "n_infra": 0, "hard_pass": 591, "rate": 0.752866}
- Ledgers: {'ledger_AR': {'err': 'no such table: calls'}, 'ledger_CTRL': {'err': 'no such table: calls'}, 'ledger_EVO': {'err': 'no such table: calls'}, 'ledger_FORM': {'err': 'no such table: calls'}, 'ledger_S0': {'receipt': 1007, 'reserved': 8}, 'ledger_SMOKE': {'receipt': 7}, 'ledger_SUP': {'err': 'no such table: calls'}}

Last runner log:
  [S0/gate] 150/337 hard=117 elapsed=1023s
  [S0/gate] 200/337 hard=150 elapsed=1445s
Last controller log:
  [2026-12-28T08:35:57Z] RUN s0: /usr/bin/python3 /data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227/code/fc_runner.py s0 --workers 8
  [2026-12-28T08:46:24Z] controller start pid=81847 workers=8
  [2026-12-28T08:46:24Z] RUN s0: /usr/bin/python3 /data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227/code/fc_runner.py s0 --workers 8
