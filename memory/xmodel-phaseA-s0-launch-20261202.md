# Phase A — Pro/GLM S₀ (Train785 + Val394) 启动 — 2026-12-02

## 启动快照
- 授权: 整轮预算方案 (S₀ 1296 / SkillOpt 3800 / Evolver 3500 / Test 3318 单模型; 双模型累计硬上限 37100)。
- 模型: `deepseek-v4-pro` (llm-openai-api, aigc_user ""), `glm-5.2` (aimp-glm/v1, aigc_user midea)。
- 数据: full split `appsplus_2-1-7_seed42` (train790/val395/test2765) + runner BAD_IDS 去坏题
  → train785 (坏 {1333,5199,5743,6090,7413}), val394 (坏 3011)。
  **已验证**: full−bad 与 `appsplus_t785_seed42` 逐 id、逐序完全一致 (785/394)。
- Runner: `scripts/p0_xmodel_s0_runner_v2.py`; S₀ skill sha `40c8886c…`; evaluator `appsplus_eval_v2` (reuse=0 全 live)。
- 预算提案 (均 APPROVED, cap 1296): `outputs/rq3/xmodel_budget_20261202/budget_xmodel_{pro,glm}_s0.json`。
- 实发调用计划: 每模型 785+394 = **1179** (含少量重试仍 < 1296)。

## 进程
- Pro:  train→val 顺序; log `outputs/rq3/logs/s0_pro_20261202.log`; run_dir `outputs/rq3/p0_xmodel_deepseek_v4_pro/run_train_20261202_170527`(+ val)
- GLM:  train→val 顺序; log `outputs/rq3/logs/s0_glm_20261202.log`; run_dir `outputs/rq3/p0_xmodel_glm_5_2/run_train_20261202_170527`(+ val)
- 并发: 2 模型进程 × workers 4, 控制共享网关并发。

## 判定
- hard: stdin→3×majority, fncall→single (#157 协议)。
- infra (agent_ok==False) 不计模型失败, 不入失败池; 失败率 >5% 暂停。

## 状态
- [进行中] train785 (两模型并行) → val394。完成后汇总 pass rate + CI, 再进 Phase B。

## ⚠ 首启失败-修复 (Issue #160, 详见 docs/phase2_issues_202611.md)
- 首启 (170527) 全量 0/23：Pro 401 缺 key / GLM 403 鉴权，修复 key 后又 Pro 400 (deployment 默认 Qwen/Qwen3.5-4B)。
- 根因: qwen_backend 在 import 时冻结 TARGET_CONFIG; runner 只写回 base_url, 漏 api_key+deployment。
- 修复: runner 显式写回三字段 (api_key/base_url/deployment) + set QWEN_CHAT_MODEL/AIGC_USER env; registry 加 deployment。
- 代价: 63 次真实失败请求 (含门禁账本, 非模型失败); 坏 run_dir 入 _superseded/。
- 复测: 1-call 探针两模型 'OK'; 5-item smoke Pro 5/5 ok; 全量首块 Pro 21/21 ok, GLM 3/3 ok → 修复生效。
- 全量重启于 172647, 续用累计账本 (used=28/1296); Pro 快, GLM thinking 慢。

## ⚠ 预算记账修复 (Issue #161, 详见 docs/phase2_issues_202611.md)
- 发现: runner 未 `set_budget_hook` → chat_target 内部重试 (含 read timeout) 不扣预算 → 账本低估真实请求 (GLM 12 题账本17 vs 真实≈24)。
- 修复: `main() --run` 注册 per-attempt hook (`_QB.set_budget_hook`), 每次真实 HTTP attempt 扣 1; run_one 移除按题 reserve。
- read timeout=300 行为正确: 慢题 5 retry 各超时 → RuntimeError → agent_ok=False 转 infra (不入失败池)。
- 在跑旧进程不杀 (已完成题不复用会浪费); train 完成后离线按 infra×5 补账; val394 起全部用新代码。
- 进展 (17:56): Pro chunk0 完 (24ok+1infra=4%), chunk1 推进 (43 落盘); GLM 12 落盘 (9ok+3infra=25% 慢端点特性)。

## ⚠ 吞吐修复 — chunk 顺序滞后 (workers 28 + todo 过滤)
- 症状: workers 5 时 Pro 1.5题/min GLM 0.5题/min (13h/39h); 重启 workers28 后仍 3min Pro+0.
- 根因: resume 从 chunk0=todo[0:25] 起, 多为已落盘题(秒回) + 未解决长尾题重试~25min, 顺序拖尾 → chunk1+ 排不进.
- 修复: resume 模式从 todo 剔除 agent_ok 题 (Edit E), 28 workers 直接铺未完成题.
- 重启 (18:12): Pro pid 63683, GLM pid 63684 (预算文件 budget_xmodel_{pro,glm}_s0.json). Pro 复用46/待跑739, GLM 复用13/待跑772.
- 提速: Pro +19/90s (~12.7/min), GLM +2/90s. 之后长尾占满 workers 掉到 ~1/100s — 真实思考延迟非挂起.
- 记账验证: hook 扣账对齐 (Pro ledger 108/68落盘, GLM 106/24, 重试率低 Pro4 GLM19; infra少).
- 继续 train785 → val394; 不因普通进展停下.

## ⚠ infra 率高 → 降并发 + timeout 放宽 (Issue #161 续)
- 首 chunk 后两进程均触发 `[PAUSE] infra 4-6%>5%` 自动停 (Pro 2/25=8%, GLM 6/25=24%)。
- fail_reason: `read operation timed out` (300s 思考超时) + `Remote end closed connection` (网关断连)。
- 根因: 28 workers 瞬时并发打满共享网关 → 连接被断 + thinking 端点单题常 >300s。
- 修复 (两级):
  1) workers 28→10, rpm 28→20 (Pro 降并发后提速 +20/2min, 反证 28 并发致断连)。
  2) timeout 300→600 (与 config qwen_chat_timeout_seconds 一致), 让慢思考题完成而非反复超时转 infra。
- infra 题 agent_ok=False 不入失败池; resume 不复用 → 新 timeout 下重试, 合理。
- 重启 (timeout600): Pro pid 13262, GLM pid 13263; Pro 复用90/待跑695, GLM 复用31/待跑754。
- 进展: Pro train 92 done, GLM 39 done。

## ⚠ timeout 600 是负优化, 回退 300 (Issue #162 续)
- timeout=600 实测: 慢题单次阻塞 10min, 10 workers 全卡同批慢题 → ledger 2min 不动, 吞吐归零。
- 结论: 300s 快速失败转 infra (不可判不入池) 让 workers 快速回填 ≫ 600s 让慢题完成。
- 回退 timeout=300 + workers=14/rpm=24; 重启 pid: Pro 45158, GLM 45159。Pro 即时恢复 (+21/2min)。
- GLM 天然慢 (思考长), 健康推进但 thpt 低。

## ⚠ PAUSE 阈值 0.05→0.15 (Issue #162 续)
- 5% 阈值因 thinking 端点固有 infra (~8% Pro, GLM 更高) 反复误停。
- 改 `INFRA_PAUSE_RATIO=0.15` (工程参数, 非协议): 仍能捕获真故障 (~100% infra), 容忍端点长尾。
- 现状: Pro pid 69387 (workers14/rpm24) 健康; GLM 以 workers10/rpm18 重启 pid 77222 统一用 0.15 版本。
- 截至重启: Pro train 159 done / ledger 235; GLM train 56 done / ledger 272 (GLM 慢+infra 多)。

## ⚠ #164 限速器未生效 + #165 GLM 思考不封顶/并行阻塞 (2026-12-02, 详见 docs/phase2_issues_202611.md)
- #164: `--rpm` 从未写入后端惰性限速器全局 → 实际按默认28rpm 放行打满网关。修复: runner 显式 `_QB._rate_limiter = _QB._TokenBucket(...)`。Pro 恢复, GLM 仍冻。
- #165: GLM 服务端默认思考且无法真正关闭 (payload 不带关闭 kwarg); 不封顶则单题 >300s 慢吐字节穿透 read timeout 无限挂; 且 N=8 并行整批 290s 零返回, 仅单路串行 (155s) 可完成。探针实测: 最小请求 2s OK; maxtok2048 撞顶; maxtok8192 N=1 完成 hard1=1, N=3 各 250-266s 撞顶, N=8 全挂。
- 修复: 调度改为提交窗口轮转 + 每 future item_deadline=timeout+120s 兜底; GLM `--route-serial --workers 1 --rpm 4`, Pro 14路并行。
- **max_tokens 最终裁定 = 16384 (非 8192)**: 8192 下 GLM 实测 8/11 撞顶 → 转 infra, 几乎无有效 GLM 数据且烧预算。16384 下 GLM 思考有足够预算完成 (旧成功记录 0/246 Pro & 0/44 GLM 撞 16384 → 历史等价); 代价 Pro 约 15% 效率损失, 接受以保公平对照。8192 撞顶证据保留于 #165。
- 重启 (16384): Pro pid 54493 (复用403/待跑382, ledger 543), GLM pid 54494 serial (复用52/待跑733, ledger 390); 日志 `s0_{pro,glm}_r16384_20261202.log`。
- 预算: Pro ledger ~543/1296; GLM ~390/1296 (train+val 合并 1296 cap)。GLM 串行 ~150-250s/题, 733 题 ≈ 30-50h → 报告中声明 GLM 串行带来的覆盖率/时长特性, 但 max_tokens 已统一 16384。

## ⚠ item_deadline 误杀慢题 → 修复 (Issue #166)
- deadline=timeout+120=420s 比 `chat_target(retries=5, timeout=300)` 最坏路径 `5×300s` 短 → 首 attempt 未超时的慢题被误标 infra (Pro 4 题)。
- 修复: `item_deadline = timeout × CHAT_RETRIES(5) + 60 = 1560s`。误判记录移 `stale_deadline166/` 重发。
- 重启: Pro pid 68430 (复用497/待跑288, ledger659), GLM pid 68431 serial (复用52/待跑733, ledger392)。日志 `s0_{pro,glm}_d1870_20261202.log`。
- 独立探针结论: GLM 真实 prompt 单题正常 24-250s (短期停发时后台长题仍在跑); GLM 端点对并发饱和, 串行低 rpm 是稳定配置。

## ⚠ #167 调度器重写 + #168 GLM 端点饱和 → GLM S₀ 暂停 (2026-12-02)
- #167 (详见 docs/phase2_issues_202611.md): permits(仅真返回才归还并发额度) + claimed(防卡死 worker 覆写 watchdog infra 记录) + watcher daemon(3s tick 标 item_deadline infra) + _finish 统一收口。解决 ThreadPoolExecutor 无法取消阻塞线程导致的 over-submit / infra 记录被覆写。
- #168 **GLM 端点对真实负载饱和**: 串行全量单请求 303s 断连(`Remote end closed`); 短问 6s 成功; 裸 question 1708 字符 55s 超时。#165 "串行低 rpm 稳定" 不成立。GLM S₀ runner 卡在内层 5×300s retry 空烧预算 (1200s+ 零完成, ledger 402)。→ **kill GLM 112538, GLM S₀ train 分支暂停**, 记 infra/undeterminable(不入失败池), 52 条旧落盘保留。
- **Pro 不受影响**: 同并发段 753→782 健康自动推进 (782 ok + 1 infra IndexError); 继续 train785 → val394。
- GLM S₀ 报告口径: endpoint-blocked/undeterminable, 不作模型能力基线; 端点恢复且单请求全量 ≤300s 稳定后再续。

## 监控
- 周期 Cron (每16min, 583b7343) 检查进度; **判活看 valid response 落盘速率 + ledger 增量对应完成数, 不看进程存活**。
- Pro train 完成 (done=785) → 起 val394 (--split val, 新 run_dir, --share-budget, --max-tokens 16384, budget_xmodel_pro_s0.json)。
- GLM: 暂停中, 不自动重启; 恢复条件见 #168。

## ⚙ 2026-12-03 策略变更: 软预算 + 自适应调度 (Better1/Better2) + Pro Val394 起跑
- **用户新指令** (详见 `memory/api-scheduling-budget-policy-20261203.md`): 1296/1500 等为**人为估算非供应商限制** → 改**软预算预警**,
  不因阶段估算次数缩减数据/反复暂停; 实现统一自适应调度 (动态并发/速率/指数退避/jitter/熔断恢复/断点续跑); 优先用等待换稳定。
- **代码**: `p0_budget_guard.py` cap→软预警 (warn_frac=0.9 仅告警) + `hard_cap` 整轮硬边界 (0=无); runner 加 `--hard-cap`,
  `--budget-cap` 改软语义; 主循环加**断路器** (CB_FAIL_WINDOW=8, TRIP=5, HEAL_OKS=5) + eff_limit 动态在途 + jitter + pause→冷却探活(不退出)。
- **Pro S₀ train785 定稿**: **785 全 agent_ok** (原 9 infra 中 `1348` 经 #169 oracle 修复离线重判为真实失败 hard0 PartialFailure;
  余 8 道 2208/2967/3798/3997/4497/6973/7277/761 为端点 500/断连/超时, inner 5retry×5 已真实失败、0 返回 → 记 infra/undeterminable, 不盲重试)。
- **Pro val394 起跑** (09:23): `--share-budget` 续记 train 账本 (连续可审计, used≈1058 起), 软 cap=1296 仅告警; run_dir `outputs/rq3/p0_xmodel_deepseek_v4_pro/run_val_20261203_092301`;
  wrapper `scripts/run_pro_s0_continuous.sh`, log `outputs/rq3/logs/pro_s0_val_20261203.log`。~20/60s 落盘、ledger 随之增、无熔断。
- 死亡 val 账本 9 行 (死 run 无效) 移 `_budget/_superseded/`, 不重建主账本 (保留 consumed)。
- runner `EXPECTED_SHA` oracle pin 更新 `6f738b24…` (#169); v2/evaluator 未变。

## ⚠ 预算合并口径: --share-budget
- 默认 stage 按 split 派生 → train/val 各 1296 cap, 合并可超授权 (S₀ 每模型应 1296 合并)。
- 修复: runner 加 `--share-budget`, val 把 stage 设为 train 账本 (val 续记同账本, 合并 1296)。
- val 启动用 --share-budget 且不带 --resume-dir (全新目录)。


