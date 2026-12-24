# 原生 SkillOpt 统一协议与三臂端到端小试（2026-12-22）

## 当前状态

**初始化规划更新：** 本页的空初始化 A/B/C 是冻结的探索性 pilot，按原配置完成，不中断、不重跑；不代表后续正式比较默认。后续统一使用原有 1797 字符非空 S₀，详见[正式比较预案](review_end_to_end_preflight.md#阶段三实验结构与接入点)。

本地 **11 项零 API 测试**及真实原生 trainer 的两轮零出站 smoke 均已通过；48 Train / 103 原始有序用例冻结。用户要求重试后授权命令获准：真实 A、B 各完成两轮，共 82 次新回执、0 infra；C 因本地模板 import 路径中断，未发请求、未做开发终评。已验证项目根路径修复，并用原冻结 runner 与账本启动续跑 `bmqarbos7`，A/B 不重发。A 选优由 5/8 到 7/8、第二轮 5/8 被拒；这不是开发终评分数。B 两轮后保留空技能。正式比较待 C 和开发终评收齐。

## 判题契约 `appsplus-round3-full-cases-v1`

- 重用 Round 3 `Eval` 的代码提取、stdin stdout 归一化、函数入口/参数、返回值比较及 Stage 5 jail，仅在本次实例关闭函数兼容 prelude（不补 `typing` 等缺失导入）。原生与历史审计文件不改。
- 原始 case 对保序、不截断、不排序、不补齐；明确拒绝空/数量不一致的 case 定义。仅规范化 JSON 单元到审计 judge 的原有序列化形式。所有有可执行代码的候选每对单独派发；崩溃、timeout、mismatch 仍继续下一对。空提取是模型错，所有预期用例记录 `empty_code`、实际派发 0，不虚报执行。候选程序绝不自动修补；仅参考预检允许历史包装函数/常用导入兼容。
- 模型错误计零或部分分；transport、jail、用例契约错误先落盘，再拒绝作为训练或选优分数。训练/选优/开发终评均经同一 `ContractRollouts`。复用 Round 3 样式 `P/F/E/T/D/M/B` 以及多用例后段失败、异常/timeout 后继续、未调用 wrapper、缺失注解导入、不等长、无效回执、独立/类方法和回执复用夹具。函数标准化及专用结果帧保留 Round 3 语义；不声称复刻历史 D5 的 stdout 污染行为。

## 冻结小试

| 独立块 | 题数 | stdin / 类方法 / 独立函数 | 原始用例 |
|---|---:|---:|---:|
| 训练第 1 轮 | 8 | 6 / 1 / 1 | 18 |
| 训练第 2 轮 | 8 | 6 / 2 / 0 | 16 |
| 选优 | 8 | 6 / 1 / 1 | 18 |
| Minimal 独立候选复核 | 8 | 5 / 3 / 0 | 16 |
| 开发终评（独立请求 ×2） | 16 | 11 / 5 / 0 | 35 |

来源为 Bolton Train，排除昨晚 40+64+64 的面板；两历史原生运行均覆盖 785 Train，不称历史未见。完整用例预检初次独立函数配额不足，最终保留训练、选优各一题；本次终评不检验独立函数泛化。该接口只在 fixture、训练和选优有覆盖。参考不通过、数据不合格或整题超过 40 对 / 180 KB 的题在任何模型评分前排除，绝不通过删减用例让其达标。见 `outputs/skill_e2e_full_contract_20261222/manifest.json`。未读取 Test / 预留 Val。

| 臂 | 保留的真实算法 | 与历史的明确差异 |
|---|---|---|
| A `A_skillopt_full_contract` | 调用本机 `ReflACTTrainer.train()`；空初始化、原生反思成功/失败、聚合、patch/rank、原生 hard gate、原生运行态恢复 | 只换 APPS loader/rollout 和模型传输；两轮；关闭 epoch-end meta/slow/appendix；统一 GLM 优化器与固定解码，关闭 native Test；未实际验收运行时接线 |
| B `B_minimal_evolver` | 单链；用真实错误、代码与全用例标签诊断；模型选局部 / 整节 / 新增 / 删除；共同题父本配对，另块复核，净收益不正保留父本 | 2 轮微型设计；不引入树、路由、Joint、额外权重。已用合成模型驱动两轮控制流 |
| C `C_appsplus_original_core` | 从仓库同域 APPS-Plus 脚本加载并调用实际 `rollout_group`、`distill_experiences`、`merge_experiences`、`compose_global_skill`；保留每题多变体、跨题合并、全局重写 | 不冒称原始主程序完整复刻；使用 2 变体、每轮最多 3 道空臂失败；统一温度/判题/出站，隐藏用例不发给 rewriter；选择为同域 net gate 的严格新高简化，无覆盖轮转、路由/历史恢复门。已用合成模型驱动两轮实际核心 |

三臂空技能开始（首次可直接新增章节），空、1797 字符初始与冻结历史 Step15 作为固定参照，不用于新训练起点。各臂同样的 **112 次推理请求硬上限 + 360 万保守 token 预留上限**，求解/编辑 cap 16384/4096，GLM-5.2、Thinking off、并发最多 8、串行跑臂。统一开发终评最多 `6×16×2=192`，与优化账本分开。算法天然所需预算不同：报告实际花费、token 与通过率，不填充无意义调用；本轮是共同预算上限下的 pilot，不声称固定实际花费的 frontier 或具有统计功效。预定最多 528 次（若全矩阵完成）。请求按阶段与题锁定，兼容已落盘回执复用，歧义预留不重发。逐轮候选、全文、diff、反馈、门控与预算写到独立输出目录，开发终评不回选。

## 复现与权限

```bash
lunwen/bin/python -m unittest discover -s scripts -p 'test_skill*contract.py'
lunwen/bin/python -u scripts/skill_e2e_compare.py  # 仅本地协议与冻结面板
```

[原生桥接](../scripts/skillopt_native_full_contract.py) 所需 checkout `/data/zhuldz/skillopt` HEAD `50fed2958b71ae24266a179ba8e791b4e00007bd`，**工作树非干净**（qwen backend 有本地修改及 APPS env 等未追踪目录），不是只执行该 git 对象。平台需明确允许执行此 checkout；live runner 会记录运行树文件哈希并在模型请求前重过本地夹具。live 载荷可能包括 Train 题面、候选技能、模型生成的代码和失败标签，目的地 `https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions`；不发送原始参考解或隐藏用例，不读取 Val/Test。用户直接审查后，以下链先验真实 trainer 的两轮零出站 smoke，**通过才启动真实优化**：

```bash
lunwen/bin/python -u scripts/skillopt_native_mock_smoke.py && \
  lunwen/bin/python -u scripts/skill_e2e_compare.py --approved-native-checkout --authorized-internal
```

后续先确认 A 真实两轮和三臂结果齐全，再汇总相对固定空技能的收益、开发差距、救回/回退、编辑粒度及成本；样本不足则只报告可行性，不做算法优劣结论。
