# 多用例判题：逐用例进程，而非整题最后一行

## 从输入到 hard

| 阶段 | 冻结 D5 | 冻结 v2 | 本轮独立契约 |
|---|---|---|---|
| 数据 | 历史调用方先 `truncate_test_code`；取 `min(len(stdin),len(stdout))` | 可在入口截断，也取 `min` | 验证原始及 runtime 两列等长、非空；21 道函数题逐对内容不损失，只按长度重排；普通题以历史缩减后的用例集为准 |
| 路由、入口 | 首个 stdin 字面量是 list 即走 fn-call；题面正则选择 `Solution().method` / 顶层函数 | oracle 根据实际 runtime 形态和题面/starter 路由；fn-call 入口从题面→starter→模型源码 | 固定经过题面、starter、参考解核对的 21 道函数题入口；禁止从候选猜入口、禁止按候选结果变换调用形状；其余 78 道用 native stdin |
| 单用例 | 参数列表按位置展开，剥掉期望外层单元素包装，严格比较（布尔不等同整数） | oracle 解析参数和期望；先按位置展开，明确失败后可换单列表形态；允许 Python bool/int 按值比较；预置导入也不同 | 同题固定参数及期望；逐个解释器、每个 PID 只装指定驱动和一个候选模块。递归保序、布尔严格；函数题 debug stdout 不是返回值，stdin debug stdout 则仍影响输出匹配 |
| 取结果 | 每个驱动仅比较当前调用结果，正常时打印一条 `ok` JSON；父进程对**本次进程** stdout 整段 `json.loads` | 逐行倒序找**本次进程**最后一条含 `ok` 的 JSON；`ok` 仍只属于这次调用，不是累计值 | 为每个预期 case 记录索引、执行状态、唯一显式布尔帧；缺失、重复、索引错、非零退出、超时均不通过；输入非法、无代码等显式短路 |
| 整题判定 | 每个用例仍继续跑，`passed/n_pairs == 1` 才 hard=1 | 同一用例可能两次调用尝试，最多计一次；`passed/n == 1` 才 hard=1 | 预期数量 > 0、每个预期用例都有明确结果且全通过。后续正确不可能覆盖早前错误 |

可核验源码（相对源仓库根目录；`manifest.json`/`replay_inputs.json` 锁定版本）：

- `for_review/code/appsplus/tf_skill_optimizer_appsplus.py:411`（分母）、`:455–505`（逐对执行和聚合）、`:511–532`（路由）。
- `for_review/code/appsplus/appsplus_eval_v2.py:179–213`（单次子进程和解析）、`:245–288`（逐对聚合）、`:485–503`（入口）。
- `for_review/code/appsplus/appsplus_eval_runner.py:69–83`：oracle 路由不等于 v2 parser；函数分支仍调用 `_evaluate_fn_call`。两条 stdin 回退均复用 frozen SkillOpt 的输入成对和输出归一规则；审计重放保留每用例 6 秒，不主张复刻 multiprocessing 外层总闸、所有 CPU 时序或第三方依赖。

## 第二轮的“多行”为什么集中在第 2、3 个用例

第二轮和第一轮共用的重放适配器有实现错误，**不是源码把全题用例放在同一进程**。旧 `scripts/b2_fixtures.py:65–74` 为当前 driver 对所在临时目录 `listdir`，将除当前 driver 外的所有 `.py` 文件交给旧 `scripts/isolated_eval.py:98–109`。冻结 D5/v2 都会把前面用例的 driver 留在同一临时目录。旧适配器在加载前置模块时对这些旧 driver 文件逐一 `exec`；它们含顶层调用，并非仅声明函数，因此当前用例的进程输出混入前面用例的 verdict，前面的异常也可能直接打断当前用例。v2 捞最后记录，常能掩盖此问题；D5 整段解析则会被这些额外行破坏。第二轮的 24 条“单因素”脚本每次只传入 `sol.py`，也同时移除了此污染，不能归因为仅修改了解析器。

本轮加载冻结文件中的评分类定义，不导入模型后端；把已选定的当前 driver 和唯一的一份 solution 文件拷入 Stage 5 jail 的新目录，按文件导入运行。D5 仍用原始解析，v2 仍用原始解析；另对**同一个 D5 子进程的 stdout**计算 last-json 反事实，再逐对 AND。这样 stdout 解析的贡献与其他规则分离。真实 D5 问题是函数自己的输出污染（夹具包含单用例和多用例）；真实 v2 风险还包括盲信兼容结果和非严格输入清点。不能凭一个 Pass 差异的方向就排除其它隐藏失败原因。

独立器的带索引帧是评审诊断协议，不是对恶意提交的安全证明；生产应使用与候选 stdout 分离的受控结果通道、明确长度、类型和身份约束，并通过受控隔离执行候选。超时/环境错误需与错误答案分开计数。`fixture_results.json` 可逐用例查看状态；`contract_records.jsonl` 是逐回答证据。参考解只用于本轮核对判题，不注入候选。
