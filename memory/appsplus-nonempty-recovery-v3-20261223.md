# APPS-Plus 非空 S₀ 恢复与零晋升诊断（2026-12-23）

- 不读取 Test 或预留 Val64，不改旧冻结目录或原始回执。复核 953 回执、1,847,961 tokens，无未决；七个完整 B/C 臂、28 轮、19 份合法改动（GLM 11、Flash 8），零晋升。
- GLM 非空 SkillOpt v3 优先 G2 四轮，沿用原生 ReflACTTrainer、原 S₀、同一模型、Thinking off、真实统一契约和原 G2 Train/selection。新目录 `outputs/skill_nonempty_recovery_v3_20261223`，按完整 canonical 原样续用旧回执；8 并发动态调节。solver/editor 输出 16,384/4,096。优化最多 224 槽、12M 保守预留（含复用），GLM 202,752 是项目模型元数据，非验证过的实际服务上限。
- 拒绝候选冻结于 `diagnosis/candidates.json`，评价 GLM 全部 11 份 + S₀，使用 G1/G2 各 12 道既有 D1，和候选训练/选择/确认互斥；288 槽、6,543,720 预留、每题每技能 1 次。未找到本轮同请求可复用回执。仅开发诊断，之后不作独立确认。
- 阶段源码：`scripts/skill_nonempty_v3.py`、`scripts/skill_nonempty_diagnosis.py`、`scripts/skill_exec_revision_v1.py`、`scripts/skill_multi_evolve_v1.py`。七臂生成→接受表和候选差异解读：[v3 研究记录](../docs/appsplus_zero_promotion_v3_20261223.md)。
- GLM G2 原生 SkillOpt 已完成 4 轮：1 晋升，选择 9/12→11/12（+16.67 pp，区间跨零）；70 精确历史回执 + 40 新发、累计 261,412 tokens、0 infra/截断。超限槽重建 44,750 canonical bytes，真实服务接受，11,574 输入/492 输出 tokens。Flash G2 重建 49,301 bytes，21 历史回执，只做离线。
- G1/G2 D2 作为修订训练；G3 D1/D2 各 12 题作为独立于诊断和修订的开发终评，重复 2 次。依据旧候选的实际新分数选择对照修订 A 或全文重写 B；两者保留 S₀，且若 A 保留无新增反馈的 E1。仅初步有效才进入从 S₀ 开始的十轮计划。
- GLM 11 个被拒候选复评完成：5 正/2 平/4 负，无 CI 下界 >0。G2/C3 由旧选择 1 救回/2 回退变为新诊断 4/1（+12.50 pp，CI [−4.17,+29.17]），按冻结规则选为方向 A 的 E0；288 真回执，447,812 tokens。
- 方向 A 真实验证完成：G3 24×2，S₀ 32/48，E0 31/48，E1 33/48，E2 36/48，原生 SkillOpt 29/48。E2−S₀ +8.33 pp [2.08,16.67]（4 救回、0 回退，分槽净 0/+4），E2−E0 +10.42 [−2.08,22.92]，E2−E1 +6.25 [−6.25,16.67]，E2−SkillOpt +14.58 [4.17,27.08]。仍不能确认执行反馈的单独效应；E2 对 E1 的 #624 两槽回退。机制 290 请求 478,827 tokens，0 infra/截断/未决，全轮新增 618 请求/1,044,356 tokens。
- 未满足“两槽均净正”的十轮入口，且 Auto mode 单独拒绝十轮出站；未启动十轮。Flash 无新评估，Test/预留 Val64 封存。推荐结构化决策级反馈、输入长度匹配对照和固定重复验证。详见 [完整报告](../docs/appsplus_zero_promotion_v3_20261223.md)。
