# 2026-12-22 非空 APPS-Plus 夜间队列启动审查

- 工作目录 `/data/zhuldz/lunwen`；入口 `PYTHONPATH=/data/zhuldz/lunwen lunwen/bin/python -u scripts/skill_nonempty_night.py --execute`。`--execute` 选择模式，不是许可。只提交这一个持久后台进程；进程内串行推进各 arm、dev、条件 H 和报告。
- 原生离线验收：`PYTHONPATH=/data/zhuldz/lunwen lunwen/bin/python -m unittest discover -s scripts -p 'test_skill_nonempty_night.py'`。只读固定 checkout `/data/zhuldz/skillopt`，HEAD `50fed2958b71ae24266a179ba8e791b4e00007bd`，本地追踪修改含 `scripts/eval_only.py`、`scripts/train.py`、`skillopt/model/qwen_backend.py`；实际运行仅 import 桥接指定的 `skillopt` 包、原生 `ReflACTTrainer` 和依赖，不执行该 checkout 的 `scripts/train.py`、不换版本。清单 pin 源码/提示文件；运行时记实际模块路径。最初 Auto mode 拒绝此验收；用户要求重试后后台任务 `bz8mw8lj2` 获工具放行。
- 唯一出站路径 `https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions`，请求与回显均须为 `glm-5.2`。solver：共同外壳、当前技能、Train 题面和接口。editor：当前技能、必要的 Train 题面／成败轨迹／生成程序／用例状态标签或汇总分、patch 和经验记录。参考解、隐藏输入输出留本地；凭据仅本地读取并用于正常 API 认证，不进消息、账本、报告。无 Test/Val loader、无外部 API 路径、无自动重发未决槽。
- 每组 A/B/C 各 224 次、720 万预留；D1+D2 192 次、600 万；H 148 次、480 万。三组含 H 上限 3036 次、9720 万预留。单共享信号量 ≤8；已知其它 GLM 任务或旧锁/未决时等待，不凭进程数推测调用余量。不执行容量探测。
- 输出 `outputs/skill_nonempty_night_20261222_v2/`（初版零 API 冻结清单保留不覆盖；v2 沿用相同题单算法并 pin 修正后的源码）；独立 G1/G2/G3、锁、每臂账本、终评账本、诊断账本及原子阶段标记。项目根 `NIGHT_REPORT.md`，同目录产物逐题逐轮 JSON。T0 15:43:30 UTC+8；交接 03:43:30，03:13:30 后不开新组/H。跨夜已启动主组继续完成。背景工作是否跨会话存活取决于工具会话/运行环境，不声明跨主机重启自动持久。
- 准备、等待许可、等待资源、真请求和完整终评分开记录。正式非空第一次请求前须有匹配 manifest hash 的 `offline_acceptance.json`。`--execute` 本身负责验收、复核和落该标记，无需单独授权第二个业务阶段。
- 16:03 UTC+8：一次性后台提交被 Auto mode `[Data Exfiltration]` 拒绝；**没有在线队列、没有新实验请求**。需通过会显示直接权限提示的模式审核上述单条命令，不使用定时器或替代端点绕过。零网络四轮原生/调度套件已通过 5 项。旧空 pilot 仍在终评（159 回执、1 预留、无 summary），另有既有 GLM 作业，批准后仍先等待资源。初版 Train 冻结确认三组各 100 题，每组 D1 与 D2 各为 9 stdin／2 类方法／1 顶层函数。v2 零出站冻结任务 `bcflcbf33` 已提交。
