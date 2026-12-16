# SECURITY_NOTES.md — 敏感信息与路径边界说明

> 本包用于独立科研审查。以下如实说明包内的敏感信息状态与绝对路径情况，便于审查者判断可否外传。

## 1. 凭据（无泄露）

- ✅ **无明文 API key / token / password**。全包扫描 `sk-…`、`Bearer <literal>`、`Authorization: <literal>`、`KEY=…` 等模式，未发现任何真实凭据。
- 所有 `Authorization: f"Bearer {self.llm_api_key}"`、`"Bearer " + config.api_key` 均为**变量引用**，运行时从环境变量注入。
- `archive/20261202/code/_env.sh` 用 `${QWEN_CHAT_API_KEY:?...}` 从环境读取，不含字面值。
- `archive/20261202/audit_runtime_20261204/models_aimp.local.redacted.yaml` 中所有 `api_key: <REDACTED>`。
- `results/thinking_3arm/flash_protocol_20261215/*/request.json` 中 `"Authorization": "[redacted]"`。
- 32 位十六进制串（如 `response_id` `defa9e8eea114c7a82f12eaa1fdd4241`）为网关响应 ID，非凭据。

## 2. 内部但非机密信息（外传前请知悉）

- **内部网关域名**：代码与日志中出现 `aimpapi.midea.com`（含 `/t-aigc/aimp-deepseek`、`/t-aigc/aimp-glm`、`/t-aigc/llm-openai-api` 等路径）。这些是可运行代码的真实 endpoint，**不是凭据**，但属企业内部信息。
- `_env.sh` 中 `QWEN_CHAT_AIGC_USER="zhuldz"` 为内网用户标识（非密钥）。
- `process_evidence/rootcause/group_responses_api_thinking_acceptance_20261214.md` 引用 `aimp-biz-id: gpt-6.2-sol` 内部业务标识。

**处置**：这些是复现运行所必需的配置，本包保留（重写为通用 endpoint 会破坏"保留真实执行代码"的要求）。**若对企业外分享，建议整体脱敏域名段**（如替换为 `<gateway>/...`），并删去内网用户名。

## 3. 绝对路径（不影响离线复算）

- 离线复核脚本（`verify/*.py`）**不依赖**原始仓库绝对路径：`PKG = Path(__file__).resolve().parent.parent`，全部用包内相对路径。
- `results/` 下约 28 个 JSON 含 `/data/zhuldz/lunwen/...`，仅作为**数据来源溯源元数据**（`skill_path`、`split_dir`、`inputs.arm1` 等字段），记录该结果由哪份原始文件产生。**离线复算不读取这些路径**，只读包内 cache/JSON 本身。
- `code/` 与 `archive/` 中部分脚本的 `config._base_dir_` 等硬编码了 `/data/zhuldz/lunwen/...`，这是**生产可运行代码的原样保留**（用户明确要求"保留真实执行代码，不重写与生产行为不同的简化算法"）。运行这些脚本需按本地路径调整，但不影响阅读算法与离线复算结果。

## 4. 符号链接

- ✅ **无指向包外的 symlink**（`verify/offline_check.py` SEC2 校验通过）。

## 5. 模型生成代码

- 包内 `results/**/predictions/*/conversation.json` 等含模型生成的解题文本，**未执行**。审查时请勿直接运行模型生成代码。

## 6. 能力边界（如实标注）

| 能力 | 状态 |
|---|---|
| 源码可读 | ✅ |
| 统计可复算（从逐题 cache） | ✅ `verify/verify_offline.py` 27/27、`verify/offline_check.py` |
| 生成代码可重评 | ⚠️ 需评测器 + 测试用例，包内含部分 |
| 完整算法可运行 | ❌ 需 API + 模型权重 |
| 端到端可复现 | ❌ 需 API 预算（本次 0 API） |
