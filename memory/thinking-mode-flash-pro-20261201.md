# Flash / Pro 思考模式究竟怎么开的 (代码层结论, 0 API)

日期: 2026-12-01 · 依据: 读代码 + 已有落盘日志, 未发任何请求

## 结论一句话

**代码里没有任何一处把 thinking 打开。** flash 和 pro 走同一条客户端路径 (同一个
`qwen_backend.py`、同一个 `QWEN_CHAT_*` 环境变量族), 二者默认都是
`QWEN_CHAT_ENABLE_THINKING=false`。关的时候**不发任何 thinking 相关字段**, 服务端
网关的默认行为决定实际是否思考 —— 这一点客户端无权断言。

## 三层控制, 只有一层真正影响请求

| 层 | 位置 | 是否进入请求体 |
|----|------|---------------|
| ① 客户端 env | `code/skillopt/model/qwen_backend.py:96` `_initial_config("target")` 读 `QWEN_CHAT_ENABLE_THINKING`, 默认 `"false"` | ✅ 是唯一真实开关 |
| ② 客户端序列化 | 同文件 `:488-489` `if config.enable_thinking: payload["chat_template_kwargs"] = {"enable_thinking": True}` | ✅ 只在 true 时加字段; false 时**整段不发** (不是发 false) |
| ③ 配置注册表 | `configs/models_aimp.yaml` / `models_aimp_flash_newgw.yaml` 中 `extra_body.thinking: {type: disabled}` | ❌ 这些是 SDK model_registry 的 provider 白名单字段, 供 ChatOpenAI/AimpProvider 用; **本项目 eval/evolver 走的是 qwen_backend 手拼 payload, 不读这两个 yaml 的 extra_body** |

角色前缀: `optimizer`→`OPTIMIZER_QWEN_CHAT_ENABLE_THINKING`, `target`→`TARGET_QWEN_CHAT_ENABLE_THINKING`。
`TF_*_ENABLE_THINKING` 也行 (_role_env 依次尝试 TF_ 前缀 / 角色前缀 / 裸名)。

## 实际跑过的实验里用的值

- `rl/train/verl1/skill_evolution/_env.sh:8` — `QWEN_CHAT_ENABLE_THINKING="false"`
- `launch_trunc_efl_evolve_v3{,_cap8192}.sh`, `launch_tf_appsplus_routing.sh`,
  `launch_validate_routing.sh`, `launch_step0_ablation.sh`, `launch_smoke_d2.sh`,
  `launch_sidechannel_{trunc,distill}.sh`, 全部 `launch_skillopt_*.sh`,
  `launch_flash_{aime24_dskills,lcb_s0}.sh`, `launch_evolver_flash.sh`(经 _env 或无显式设置)
  → 一律 false。**全仓 `grep -rn ENABLE_THINKING --include=*.sh` 没有任何 `=true`。**
- `scripts/rq3_a_s0_train.py:73`、`scripts/rq3_a_s0_probe.py:43` — 硬编码 `"false"`,
  并在落盘元数据里把 thinking 记成字符串 `"server_default"` (`rq3_a_s0_train.py:107`),
  即 **客户端明确承认自己没管 thinking, 由服务端决定**。
- flash 与 pro 的差别**只在** `QWEN_CHAT_MODEL` / `QWEN_CHAT_BASE_URL` / `QWEN_CHAT_API_KEY`,
  思考开关完全相同。

## 已知冲突 (未决)

- `docs/phase2_issues_202611.md` #118 说 thinking 是关的; #120 从 completion 均值 36.5k
  推断是开的。两者都基于**被截断的响应**或 run 级聚合, 不是能区分根因的证据。
- 探针 `outputs/rq3/probe_think_6482.log`: 显式发 `enable_thinking:false` → 300 s HTTP 500;
  `..._trunc.log`: 截断到 512 OK, reasoning_chars 0。都不足以下结论。
- 要判定只能用「同题同参, 显式开 vs 显式关, 比对 reasoning 字段/completion_tokens 分布」
  的成对探针 (脚本已存在: `scripts/rq3_probe_thinking.py`), 但这**需要新 API 请求**,
  本轮简报明确禁止, 故挂起。

## 教训

1. 读配置 yaml 的 `extra_body` 不等于读实际请求体 —— 必须看真正拼 payload 的代码。
2. "enable_thinking=false" ≠ "thinking 关了", 而是 "客户端没表态"。要真正关死某些网关的
   thinking, 需要显式发 `enable_thinking: false` 而不是省略 — 但当前后端在 false 时是省略,
   若某网关默认开思考, 我们会吃到 thinking 且无感知。
3. 评测/进化实验如果模型侧默认思考, 则 cap 截断风险与 token 成本都在 S₀ 和测点上同等存在,
   对配对比对的影响是「噪声放大」而非「系统性偏差」, 但不影响本轮 P0-2 的判分层修复。
