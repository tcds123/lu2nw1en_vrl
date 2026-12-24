# 2026-12-22 · 原生 SkillOpt 统一契约等预算 pilot

[设计、结果与复现](../docs/skill_e2e_full_contract_20261222.md)。停止切词、删除、Joint、选优权重；历史 Step15 仅冻结对照，不作训练种子。A 真正 ReflACTTrainer，B Minimal 双门单链，C 同域 APPS 原函数核心精简。一样空技能、GLM off thinking 并发8、两轮、每臂112调用及3.6M预留 token，独立 Dev16×2。48 道分块互斥 Train / 103 原用例；785 均有历史暴露，不读 Val64 或 Test。严格保序、不调短、不补候选 import，超时不中断剩余用例，infra 不喂优化器。11 项本地夹具通过，包括 mock B/C 两轮和 A 共享 rollout 桥。

初次 Auto mode 拒绝导入单独 checkout；后续用户要求重试，工具授权后台 `b6qc8s0gm`。原生两轮 smoke 验收通过；线上 A 完成 48 次 / 98,301 tokens，选优 5/8→7/8（接受）→5/8（拒绝），最终 1,612 字符；B 完成 34 次 / 41,152 tokens，最终保留空技能；共 82 个回执 0 infra。C 进入时 `experience` import 失败，C 0 请求、Dev 尚未运行。已离线验证显式根路径 `PYTHONPATH=/data/zhuldz/lunwen`，用相同冻结 runner 启动 `bmqarbos7` 续跑 C/Dev、复用 A/B，未改 manifest。问题见 `docs/phase2_issues.md`。

用户随后更新初始化规划：不动、不重跑此空初始化 pilot；后续主实验统一原有 1797 字符非空 S₀，按同起点、数据、判题、总推理预算比较；空技能仅作推理基线、原生历史复现、一次 GLM-5.2 初始化消融。原生历史配置与统一非空适配版分别标注，不扩双初始化矩阵。详见 [正式比较预案](../docs/review_end_to_end_preflight.md)。
