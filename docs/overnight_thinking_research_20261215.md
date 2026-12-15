# Thinking 科研主线 — 机制发现、证据与三臂计划 (2026-12-15)

> 用户口径 (2026-12-15): 不因历史 V3.2 可能本来就在 Thinking 而悲观/取消; 历史推理证据缺失如实记录,
> 不反推历史; 门禁放宽 (部分截断可接受); 优先选 V3.2/Flash 中实际可用者, 尽快冻结并跑 S₀/Evolver/SkillOpt;
> 不人为加防截断机制; 报告三臂准确率/配对增益/完成率/截断率/资源成本。

## 1. 关键机制发现（有原始证据）

### 1.1 GLM-5.2 不认识 `chat_template_kwargs.enable_thinking`
`scripts/diag_thinking_field_matrix.py` → `outputs/xmodel/thr_matrix_glm_simple_20261214.jsonl`:
无字段 == B(enable_thinking)== C(thinking.type) == D(reasoning_effort) 全部 4096 打满无答案。
→ 字段参数对 GLM 无效，无法开/关思考。**"GLM Thinking 全截断" = 用错字段的测量伪影 + 题目太难。**

### 1.2 DeepSeek-V3.2 原生命令是 `reasoning_effort`
同文件 `thr_matrix_v32_simple_20261214.jsonl`: 无字段/B/C → 秒答无 reasoning; D/F → reasoning_content 非空。
`_post_chat_completion` 已修（`QWEN_CHAT_THINKING_FIELD`: enable_thinking|reasoning_effort(默认)|auto）；
对话式接口（chat_target/chat_optimizer 等）也改为接受 reasoning_effort（真实仓库文件 `skillopt/model/qwen_backend.py`）。

### 1.3 三模型行为矩阵（真实 LiveMath 题）
| 模型 | Thinking 证据 | 典型 202512:25 | 典型 202602:41 |
|---|---|---|---|
| GLM-5.2 NB（无字段） | 默认思考（mini 测试 33→130tok；但 API 常连接中断） | 不稳定（S₀ 65 题 pass 0.169，54 错仅 0 对，见 §2） | 秒答 C 正确 |
| V3.2 @32K reasoning_effort=high | reasoning_content 非空、可 stop 出答案 | 1.0（多次） | 0（推理长、答案错误） |
| V4-Flash（`thinking.type=enabled`） | 信息全在 content 流式，**无独立 reasoning 字段** | 1.0 | 常 32K 截断 |

V3.2 12/13 题重测 (`thr_v32_*`): 6 stop / 4 length，个别死循环 "A. A."、暴力枚举；
无系统性截断 → 门禁 5/6 完成、2/6 正确。

### 1.4 GLM NB S₀（65 题，无字段，经 backend，`outputs/overnight_thinking_20261215_glm/s0/s0_results.jsonl`）
pass=0.169，not-thinking 下 54 错/仅 1 对（题目太再生 → 答案几乎全是文本里的字母 + 大量连接中断）。
对比历史 GLM NB S₀ 0.202（不同 runner/口径）→ GLM NB 的"可用"结论在不同 runner 下不一致，需保持谨慎。

### 1.5 200 倍 → 200 秒？Flash 证据来自旧探针
`flash_livemath_think_*.jsonl`: 32K 下 202512:25 答对 9.8K tok；202602:41 328 秒 32K 截断。
→ Flash 也可能在部分题上正常作答；但**无 reasoning_content 字段** → 独立证据弱（Native Thinking 验收不通过）。

## 2. 三臂基础设施（已完成, 只在显式启动时生效）
- `scripts/v3_thinking_launch.py` — 单一入口: `--arm s0|evolver|skillopt [--backend glm]`；三臂同 env/route/Solver 配置；
  记录器 + RPM guard + session 文本 (sessions.jsonl)；V3 split (`_v3_thinking`: train=12, val=53 → probe 65, test=占位)。
- `scripts/v3_thinking_common.py` — 记录层 (reasoning 全文/finish/usage/skill_hash) + RPD guard + skill 写捕获。
- `scripts/v3_rpd_coordinator.py` — 跨进程 RPD 配额（默认 state 在 `/data/zhuldz/v3_runs/rpd_state.json`）。
- `scripts/run_replay_eval.py` — `skillopt-eval`（SkillOpt 内置 eval_only，同口径 shuffle）与 `gate`（backend 直评，带记录）。
- `scripts/verify_thinking_evidence.py` — Incompleteness 探针 (错误提示注入 → 看推理是否识别/反驳)。
- `scripts/thinking_s0_gate.py` — 6 题门禁 (备用对照)；`scripts/v3_thinking_commit.py` — 锁内 run 落盘。

## 3. 进行中 / 已知问题
- V3.2 evolver smoke (pid 见 long-running-runs.md)：S₀ cache 55 题, base pass=0.273, 候选生成中。
  记录文件 `outputs/overnight_thinking_20261215/evolver_smoke/requests.jsonl`。
- GLM backend `chat_target` 无字段时挂 ~30min 线程（payload stream=False, chat_template_kwargs=None）→ 连接被关闭；
  待 kill 后改用显式 fast config 或流式。
- GLM NB S₀ pass 0.169 vs 历史 0.202 的差异待隔离 (runner/口径)。
- 环境多次卡顿 (date 跳 12 分钟, 进程存活但无输出) → **正式 run 放 `screen` 会话**，输出到锁定数据盘 `/data/zhuldz/v3_runs/`。

## 4. 正式三臂启动命令（待冻结）
```
screen -dmS v3s0     python scripts/v3_thinking_launch.py --arm s0 --out /data/zhuldz/v3_runs/v3_<tag>/s0 --ids <65> ...
screen -dmS v3evo    python scripts/v3_thinking_launch.py --arm evolver --out /data/zhuldz/v3_runs/v3_<tag>/evolver --iters 1 --train_n 12 --eval_k 1 --n_parallel 3 --probe_ids <val53>
screen -dmS v3skopt  python scripts/v3_thinking_launch.py --arm skillopt --out /data/zhuldz/v3_runs/v3_<tag>/skillopt --epochs 1 ...
python scripts/v3_thinking_commit.py   # 定期把 /data/zhuldz/v3_runs/ 提交到 outputs/
```
