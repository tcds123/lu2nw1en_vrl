# Stage 5.1 启动前生产路径验收（2026-12-16；源码审计，0 API）

> **2026-12-16 范围修订**：本文中"必须先建独立 Audit / 新题集"等条款已被 [stage5_appsplus_scope_revision_20261216.md](stage5_appsplus_scope_revision_20261216.md) 取代。历史 Val 仅作受限机制比较（历史使用）；Test 仍严格隔离；付费 NO-GO 不变。本文其余内容保留为证据记录。

**总体 FAIL / 付费 NO-GO。** 未执行 GLM launcher 或任何可能触读正式 Test 的路径。以下检查沿 `scripts/xmodel_evolver_glm_launch.py:140` → `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py`（下称 `E`），以及所加载的流式/Thinking patch。独立 Mock 不在这条调用链，不能记作生产验收。

| # | 验收项 | 实际生产证据与结论 | 放行条件 |
|---|---|---|---|
| 1 | 第二轮实际 committed 父本 | **FAIL**：`E:2011` 的 `rollout_group` 每轮都用 `s0_train`。`E:2031` 传 `_committed_S` 给 compose，但仅 v2 分支读它（`:992`–`:1005`）；旧分支仍读初始值（`:1008`–`:1017`）。接受仅更新 best 和 committed（`:2147`），不能证明 forward 继承。 | 两臂统一 parent-fed；在真实入口拦截轮 2 生成/合成，证明它们的入参 SHA 等于轮 1 committed，而不是 proposed 或初始 SHA；分别强制首轮接受、拒绝。 |
| 2 | A0 原蒸馏、合并 | **既有能力可用，A0 未接线**：`E:940`–`:958`、`:961`–`:980` 的 `v2=False` 保留旧模板、提取和失败 fallback。当下没有已冻结的 Stage 5 A0 binding；`E:813` 未设 `TF_MECH_HINT=0` 会默认机制桶。 | 冻结旧模板/配置哈希；同输入下旧蒸馏、merge prompt 与 fallback 对照一致。两臂运行层显式 Generic 与共同父本，禁止继承环境默认。 |
| 3 | A1 证据与真局部操作 | **FAIL**：`E:899`–`:935` v2 可读 `test_fail_reason`，但只是把摘要拼进提示；`E:993`–`:1005` 仍要求并接受整段文本。 | 接结构化 evidence/decision/patch；核对真实 source response、qid、scope、trigger。模型不直接提供整份可提交 Skill。 |
| 4 | 父本/原条款/操作哈希验证 | **FAIL**：生产走 `clean_skill_text`（`E:1005`），没有 before-hash 与操作校验；仅 Mock 实现（`scripts/stage5_knowledge_mock.py:127`）。 | 在真实入口拒绝 stale parent、stale clause、越权、保护段、冲突、非局部操作；证明 Gate 未看到非法文本，且不触发额外抽样。 |
| 5 | 原子应用与失败回滚 | **FAIL**：生产将候选、经验、`pre_eval` 拆成独立文件写入（`E:2033`–`:2044`），`done` 直接覆写（`:2211`–`:2218`）；异常 fallback 不是事务。 | 写 staged blobs 及带 hashes 的状态；同文件系统临时写入/fsync/原子更名完成 commit；崩溃时只认最后合法 commit，禁止部分写入和重复提交。 |
| 6 | 未触碰字节与顺序 | **FAIL**：v2 整段模型输出清理，没有字节保护；只有 Mock 的结构级保持。 | 真实 S₀ 解析/渲染 round-trip，检查分隔符、Unicode、末尾 LF、保护段、clause map 与 wire prompt；用实际字节对比而非仅标题或字符数。 |
| 7 | 三类稳定 ID | **FAIL**：`E:883`–`:889` 只有位点 score/skill/失败摘要；`:2023`–`:2029` 汇集字符串。未产出出现 ID→知识 ID→条款 ID 账本。 | 逐阶段事件不可变、跨轮 hash 可追溯，允许显式 unknown；用真传输入口的离线 golden fixture 回放。 |
| 8 | 去重血缘 | **FAIL**：`E:961`–`:980` 返回聚合字符串，没有 source→保真代表→最终 clause 映射；不能区分有效重复与静默丢弃。 | 每 occurrence 有明确决策，去重必须指向保真代表，从最终条款可回查所有来源、合并理由和原始响应 SHA。 |
| 9 | 父本 / 池 / 预算断点恢复 | **部分能力，FAIL**：`E:571`–`:603`、`:1976`–`:2008` 支持 done/pre_eval 与部分 Val salvage，不能恢复本轮训练已完成题及 transport 尝试额度；也没有原子绑定提交父本、池、ledger 与 cursor。 | 绑定提案/提交、池、题/槽/阶段游标、逻辑调用与已保留 attempts/tokens。测试崩溃在发送前、发送后未收到、响应已记、轮提交前后；不确定已出站的请求按已花额度计，不静默 replay。 |
| 10 | 所有角色出站与实际模型 | **FAIL**：launcher 设配置并安装 stream/Thinking（`:66`–`:88`），`scripts/glm_thinking_off_patch.py:34` 最外层注入，`scripts/qwen_stream_patch.py:30` 发流式并聚合；没有覆盖所有角色和 retry 的脱敏最终 wire ledger。`E:162` 的 `_usage` 不构成持久账本。 | 在实际发送前拦截并断网，用真实入口覆盖 Solver/父本/Gate/Audit/SkillOpt 和 rewriter/distill/merge/compose，各记录 route、请求/回显模型字段、思考字段/原始独立轨迹状态、temp、cap、stream、finish、usage、attempt、role、qid 和 skill SHA。真实网关身份仅可由同部署已有可信原件或另授权验收，不由离线构造推断。 |

## 额外硬阻塞：`--skip_test 1` 仍读 Test

launcher `:107`–`:130` 的 placeholder 只替代 S₀ Test 缓存参数；`E:1812`–`:1816` 仍无条件读取 `test` split，`:1852` 重建它的 cache；`:2274` 才跳过末尾 Test 执行。**不得用当前 launcher 做本轮 dry-run。** Stage 5 生产入口必须使用 Train/Gate/Audit 的显式路径白名单、不构造 Test 路径；验收要在文件 open 层阻断 Test 与网络传输，再用隔离夹具跑真实入口。不修改旧正式路径来掩盖这个缺口。

## 下一次实作验收顺序

1. 先独立的无 Test 入口 + 明确的 A0/A1 配置绑定、文件/网络守卫；再接已有生成与 Net 门控，不改算法、温度和稠密调用顺序。
2. 接入字节保真的局部补丁、血缘和事务；用假传输执行**真实入口**两轮及 crash injection，记录恢复后的哈希、收据与额度。新增同协议父本评分只作血缘诊断，不回写 Gate。
3. 两臂全角色 wire 的脱敏 ledger、尝试上限、token 上限、协议/部署身份齐备；外部 Audit资格和预算另签。隔离修复不能直接记为历史结果修正。
