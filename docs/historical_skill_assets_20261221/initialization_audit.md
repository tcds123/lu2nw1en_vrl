# 初始化与外围请求核查（2026-12-21）

**历史原生 SkillOpt 从空组件训练，但项目历史正式测试的 S₀ 不是空组件。** 近期 pilot 没有发明这 1797 字符：冻结文件与历史 `initial.md` 及 12-02 归档 scaffold 逐字节相同。新实验里的空臂控制的是「不给技能」，不是重跑论文正式 S₀；附加的非空臂才控制这个 scaffold 的边际效果，但仍使用新的统一契约外壳。

| 阶段 | skill 加载 | system / user 与评分 |
|---|---|---|
| 历史 GLM / Pro 原生训练初始 v0000 | 两份归档 v0000 均为 0 bytes；配置均写相对 `skillopt/envs/appsplus/skills/initial.md`，trainer 只在该路径存在时加载。空组件是直接证据；实际运行 CWD 导致未加载仍是可解释机制，不是已取得的启动回执。 | `rollout.py::_build_system` 对空文本省略 `## Skill`，`_build_user` 在题目后强制 stdin/stdout。两套源码所指的同名模板目前哈希一致；重建空 system SHA-256 `4fbece7c1f2a782e375d0c3218fa00960db87225f3d648681e030b4e866ae0e1`。两模型训练记录分别保留；缺逐请求字节，不能宣称实际历史完整请求相同。native stdout 评分。 |
| GLM 历史正式测试 S₀ | `outputs/rq3/glm-5.2/rq3_test_20261207/s0.launch.log` 首行 `initial.md(1797B)`，同批及 `formal_test_20261211/test_s0_summary.json` 都记该文件路径及长度；1797 是 `len(str)`，不是 UTF-8 字节。 | `scripts/rq3_run_eval_test_s0.py:122,244` 读取内容并交 `run_one`，`tf_skill_optimizer_appsplus.py:729` 复用 native builders，后面用 D5。启动摘要 cap 16384、temp 0、stream true、显式 `chat_template_kwargs.enable_thinking=false`。 |
| Pro 历史正式测试 S₀ | `scripts/rq3_b_eval_test_s0.py:37,138,173` 使用同一绝对 `initial.md` 后调用 `ev.run_one`；聚合 `outputs/rq3/deepseek-v4-pro/test_s0_summary.json` 证实 Pro route/decoding，但不像 GLM 那样含技能路径/长度/哈希。此处属源码支持的重建，不能声称历史请求字节已绑定；恢复/补跑亦不据此合并。 | 同 builders 和 D5 路径；该 S₀ 运行摘要 cap 16384、temp 0、stream false、thinking 字段省略 (`server_default`)。12-11 Pro Evolved/SkillOpt launch 则另记显式 off；不得以两候选设置倒填 S₀。 |
| 近期 pilot | v3 `s0_skill.md`、外部 native `.../skills/initial.md`、`for_review/archive/20261202/data/skills_s0/appsplus_s0.md` 三者相同：1811 bytes/1797 chars、SHA-256 `40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2`。native builders `.strip()` 后放到 `## Skill`，历史外壳下重建的非空 system 为 3068 bytes、SHA-256 `37e888a82abaaa9bc172533171c5a2e9e9058f07c4851f325bdff242cf4bfd75`，不是线上收据。 | pilot 把契约和技能放在 system，并声明任务契约优先；user 仅题面。不是历史 native 的 stdin-only 请求。 |
| 冻结的 480 次及随后 160 次 | 四种技能分开：空、同一 scaffold、GLM Step 15、Pro Step 8。只在**新实验内**两模型用相同可见模板与严格 Contract judge；请求身份含模型、路由，绝不跨模型复用。 | 统一 system 使用 `## Skill` 插槽、空则省略；题面和显式契约在 user。原 480 脚本/配置保持不变。附加只换技能组件，历史模板/历史 API 模式不移植进该对照。 |

## 附加对照约束

仅当原 480 账本产生完成报告后才启动，读其实际 manifest，完全保留相同 40 ID、截断后用例和契约、模型路由、temp=0、cap=16384、stream、thinking 字段及同一判题代码。额外最多 GLM/Pro × 2 样本 × 40 = 160；不得复用历史 Test 或 Val。兼容性必须逐调用核验模型/路由、消息全文、参数、skill、ID、judge/case hash，且每题同一回复不能充作两个独立样本；近期 pilot 默认外壳不同，不能因为技能 SHA 或题号相同就复用。原队列三个已评臂全部复用，不重新生成。

主报告：在每个模型/路由层用四臂完整题作为共同基准，列全分母与缺测，按题重采样同时保留两次样本；附同一文本两次通过翻转、各批净差、逐臂硬通过率、救回和回退。主对比为 `pilot−empty`、`GLM Step15−pilot`、`Pro Step8−pilot`；两份技能分别在源模型和另一模型上的效应对比，跨模型使用共同题按同一题级 bootstrap 计算差中差。另列 `Step15−Step8` 作描述性对照。两批同正与合并区间下界 >0 才考虑冻结技能进下一轮条款验证；小分层不作显著性排名。同题的新时间窗口仍可能有服务漂移、同样的序列化配置不消除时间混杂；报告实际开始/结束时间、回执模型、stop/length/infra 与 reasoning 字段观测。

**状态**：原 480 实际启动再次被 Auto mode `[Data Exfiltration]` 拦截，0 发送；附加 160 仅做离线准备，不启动。未读 Test 数据或历史逐题产物；正式测试证据只查源代码、聚合元数据与启动头。未使用预留 64 道 Val。
