# APPS-Plus 非空 S₀ 夜间队列｜2026-12-22

- T0 取首次主机核验 15:43:30 UTC+8；交接 12-23 03:43:30；可选阶段停止新开 03:13:30。
- 仅 Train；不读 Test、不解封预留 Val64。三臂 GLM-5.2，原始非空 S₀（SHA-256 `40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2`），温度 0／Thinking off／流式，完整用例契约。各组相互独立，顺序 ABC / BCA / CAB。
- 每组各优化臂 224 请求／720 万预留，终评 192／600 万，H 148／480 万。主线优先 G1/G2，不按开发分调度。参数和 ID 以新输出 manifest 为准。
- 开始时旧 pilot PID 130734 仍在终评；另有四个 Stage 5 GLM 进程。未知共享余量时仅离线准备，未为新实验出站。
- 原生 checkout 首次被工具拒绝，用户要求重试后获准做零网络验收。修正合成夹具和轮次落盘后 5 项全过（真实原生 4 轮、账本精确重建，B 每轮确认、C 每轮三来源，锁、调度、同文本终评槽）。初版冻结文件保留；正式入口指向 v2 并重新 pin 修正后代码。
- 一次性线上命令最初被 `[Data Exfiltration]` 拒绝，后经用户要求重试，后台已运行 `bpblypetp`（PID 47247），v2 冻结三组；16:07 状态 `waiting_resource`，下一项 G1/A，0 新线上请求。见 `docs/appsplus_nonempty_night_launch_20261222.md` 与 `docs/phase2_issues.md`。
- 旧空 pilot 自然结束（`bmqarbos7` exit 0），三臂优化 48/34/69 回执，开发 192/192 回执，0 未决/infra。16 道开发题×2：固定空 16/32、固定非空 16/32、Step15 17/32、A 15/32、B 16/32、C 14/32。A/B/C 相对空 −3.125/0/−6.25 pp，区间均包含 0；只作探索。192 次开发共 383,739 tokens。原目录 `outputs/skill_e2e_full_contract_20261222/summary.json` 保持不变；另有 Stage 5 GLM 作业，不能把旧 pilot 退出当作共享余量已核实。
- 2026-12-23 03:17:37（UTC+8）新队列按截止规则正常交接，`bpblypetp` exit 0。三组各 100 题、两套验收标记均完整；既有 GLM 作业仍在，共享余量未核实，G1/A 未开始；0 新请求、0 已预留、0 未决，未读 Test、未解封 Val64。`NIGHT_REPORT.md` 已补交接。固定窗口已过，原命令不能直接恢复；下次先核实容量，再以新窗口冻结运行身份，核验复用原题单。
- 12-23 续跑准备：`scripts/resume_skill_nonempty_night.py` 已核对原 manifest、全部本地/原生 pin、原始 S₀、300 道题和三臂首次 solver 提示，没有重跑完整验收。新隔离目录 `outputs/skill_nonempty_night_20261223/`，已写 `protocol_link.json`；新的 12h 仅在满足容量并正式启动时起算。Stage 5 两条 GLM 作业各同步一条；同网关另有 Pro/Livemath，实际 rollout 用 12 workers，未证明 `--max_api_workers=8` 限制该路径，未取得路由隔离或共享上界。暂未出站，不静默等待。2 路启动所需为其它共享客户端上界 ≤10，或等价的独立配额证明。未读 Test / Val64、未干预其它作业。扫描工具 `rg` 曾在单次命令不可用，已用本地 `grep` 核对。  
