# SkillOpt Thinking 冒烟：模型名来源与传输证据（2026-12-15）

## 零 API 取证

1. 外部工作树 `/data/zhuldz/skillopt/skillopt/model/common.py:27` 的上游默认表把 `qwen_chat` 映射为 `Qwen/Qwen3.5-4B`。`.env.example:28-29` 只是注释示例（`localhost:8000`）；运行目录没有启用的 `.env`。外部 git 浅克隆最早可见快照 `50fed29`（2026-07-14），不是可证明的上游首创提交；本论文仓库最早引入为 `44b6d06`（2026-10-30），迁入 `baselines/skillopt/`。已搜索两工作树（包括常见忽略的产物）和可见 Git 历史。
2. 旧 wrapper 在 import 前给环境写入 V3.2 模型和公司 base URL，但传给 `train.py` 的是 `--target_backend qwen_chat --optimizer_backend qwen_chat`，没有 `--target_model`、`--optimizer_model`。基础 YAML 模型是 `gpt-5.5`；配置解析先合并 YAML、再应用 CLI，`train.py:490-513` 把两角色的未显式覆写 sentinel 换成 Qwen 默认名。`trainer.py:690-693` 把最终配置写入 backend，覆盖 import 时已有的 `QWEN_CHAT_MODEL` / `*_DEPLOYMENT`；`qwen_backend.py:414` 将该名填进 body。对旧/新参数均调用真实 `parse_args/load_config`，零网络复现了覆盖和修复。`qwen_chat` 是传输适配器名，不是本地模型执行器。
3. URL 与模型独立。`qwen_backend.py:91-94,119-136,210-214,356-376`：初始 URL 角色 env 优先、其次通用 env；trainer 若给了显式配置则可覆盖。旧 `config.json` 没有 URL override，manifest 保存通用 V3.2 base URL；因此可重建预期 POST `https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1/chat/completions`。历史没有保存实际打开的 URL 或完整 role-URL 环境，不能把重建当传输日志。backend 可在最终 transport 强制 `stream=true`；旧 recorder 在上一层，不能将它记录的 body 片段误作完整出站。旧 optimizer 的 `high` 与 manifest 的 `medium` 不符：外部字段 helper 查小写角色前缀，旧 launcher 只写大写前缀，落到默认。新 SkillOpt 分支补齐小写字段前缀，不改其他臂。
4. 旧脚本装的是限速、记录与 session 包装；没找到响应 mock、fixture、fake HTTP 或本地权重调用。在 `scripts/v3_thinking_common.py:128-160`，`orig()` 返回后才写 `requests.jsonl`，其中 `model` 来自 **`payload`**，推理、正文、结束原因和 usage 来自 **响应**。例如 `skillopt_smoke2/requests.jsonl:1` 同时有请求侧 `model=Qwen/Qwen3.5-4B`、`reasoning_effort=high` 和响应侧 `stop`、8502 字符推理、usage。两批日志分别有 18 / 26 条这样的返回记录，含真实 rollout 产物；不是仅构造请求。这是网络传输并取得生成响应的强证据。由已核查 transport 可高度确信发出了含该名的请求并取得可解析响应，但**没有历史原始 HTTP 状态码、网关请求 ID、原始响应 `model` 或完整出站体**。不能声称当时具体是 HTTP 200，不能确认网关接受该名后怎样映射，更不能确认权重是 Qwen3.5-4B。
5. 已查项目常用模型目录、Hugging Face 缓存、进程及监听端口：未发现 Qwen3.5-4B 权重或对应推理进程，localhost:8000 未监听。工作区的 Qwen3-4B-Instruct 和另一项目的 Qwen3.5-27B 不是该模型；项目模型 YAML 未找到配置这个精确模型名的远程服务。以上不能证明公司网关未部署该模型，只说明本次没有本地执行或独立 Qwen 路由的证据。

## P0d 与影响范围

`/data/zhuldz/skillopt/outputs/p0d_run.log:6-9,29` 和 `outputs/p0d_native_rerun_20261130/config.json`（外部 SkillOpt 根目录下）保存两角色均显式解析为 `/model/DeepSeek-V3.2`、`qwen_chat`；历史记录 `memory/mathline-weekend-execution-20261128.md:1099` 表明它直接启动原生 `scripts/train.py`，用冻结 1:3:6 split（18/53/106）和 1018 字符公共初始 Skill。旧冒烟经 `v3_thinking_launch.py` 使用 `_v3_thinking`，省略两角色模型，且从 lunwen 解释了 SkillOpt 相对路径，从空 Skill 开始。两者不能混计；没有发现 P0d 受这个缺省覆盖影响，**不撤销历史 P0d 结果**。

定性为**冒烟启动参数/配置覆盖 bug**（确有请求侧名称错配），兼有日志证据边界误读；不是已证实的服务端路由错误或本地推理。此前「实际请求 Qwen」指 body 的模型名，不代表实际由 Qwen 权重服务。旧冒烟不用于 V3.2 同模或正式三臂验收。

修复限新启动 `--arm skillopt`：CLI 锁定两端 model、两端路由、绝对 S₀ 路径与角色 Thinking 字段；不修改外部 SkillOpt、公用默认、GLM 或正在运行的 V3.2 S₀。

## 修后唯一实网请求

`outputs/diagnostics/skillopt-model-identity-20261215/`。真实 trainer 配置 → 原生 Solver rollout → qwen_chat → urllib。验证脚本只替换首个 rollout 的题目为一道合成题，并在真实传输处记录；不提供模拟响应，最多发一次，无重定向、不运行训练或正式题目。

- 实际 POST `https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1/chat/completions`；出站 `model=/model/DeepSeek-V3.2`, `reasoning_effort=high`, `stream=true`, `max_tokens=8192`, `temperature=0.7`。
- HTTP 200；SSE 生成数据回显 `model=/model/DeepSeek-V3.2`，completion ID `81a983ac7ef9416dafa1dd1f97b220a2`，未见 `X-Request-Id`。原生 `delta.reasoning_content` 非空，usage 报 133 reasoning tokens；`stop`、`[DONE]`，正式 Solver 路径返回 `<answer>A</answer>`，本题通过。
- 本次仅验 Solver 的网关回显和 Thinking，不是物理权重证明，也不是 Optimizer 实网验收；两角色配置已通过离线检查。旧事故的原始响应不可由修后请求补证。文件语法与本次跟踪文件 whitespace 检查通过；全仓 `git diff --check` 仍报无关既有 `memory/cross-model-summary-correction-20261214.md:34` 行尾空格，未改该文件。未重跑 P0d / GLM / V3.2 S₀。
