# P0 阶段 1 · Val394 S₀ 基线 (2026-12-02, 295 live + 99 复用)

## 结论速览
- **Val394 S₀ (evaluator v2) = 279/394 = 70.81%**, 95% CI [66.24%, 75.13%] (seed42, 10k)。**串行权威值** (394 份 response 串行全量复判, `_lineage_20261202/serial_eval_394.json`)。
- 计数闭合: **279 pass + 115 fail + 0 infra = 394**; 坏题 3011 排除 (=395−1)。
- 资源 (单次全量): 295 live 调用 + 822,874 tokens。**累计全部 run: 1,321 live / 3,647,980 tokens** (超范围, 见下)。复用缓存 99 道 (v2 复判 63/99)。

## 失败分布 (按路由, v2)
| 路由 | 题数 | pass | PartialFailure | TFE | Timeout |
|---|---|---|---|---|---|
| stdin | 337 | 263 | 73 | 0 | 1 |
| fncall_cls | 45 | 6 | 37 | 2 | 0 |
| fncall_def | 12 | 10 | 1 | 1 | 0 |

- **fncall_cls 仅 6/45** = S₀ 主要薄弱点 → 下一阶段 Evolver 候选主攻方向 (待验证假设, 非结论)。
- partial 28 道, 覆盖率 mean 0.548 / median 0.667。
- Timeout 1 道 (stdin) = 模型代码层超时, agent_ok=True, 计失败非 infra。

## 关键方法 (隐藏依赖, 详见文档 §7)
- test_code 用 **raw** (dict→json.dumps), 不 truncate (truncate 重排 → 2009 假翻转)。
- 无 starter_code, 传 `""` (抽 starter 会反向翻转 2066/4870)。
- stdin 题 **3 次多数**, fncall 单判。非确定性已核实 (Issue #157): 串行 394×5 = 0 不稳 / 279; 8 路并行仅 **4519** 翻 (pair1 模逆 ~2.18s 撞 8s slab 超时)。默认串行/低并发判。
- finalize 只读 `responses/`, 不读 chunks (#158)。
- 复用 63/99 vs 旧 argv 65/99: 2 道差 = v2 非确定性, 非口径错误; v1 不进门控。

## 过程缺陷 (已记录, 需知情)
- **实测对账**: 5 个 run 目录累计 **1,321 live 调用 / 3,647,980 tokens** (113635:295; 121518:141; 123056/124308/124620 各 295)。远超"本轮 295", 因修 runner/重算 hard_v1 误触发。旧稿"885/2.47M"低估已更正。
- 原始 responses 全保留; 394 份 response **字节级一致** (首生成=最终基线), 基线数字 (279) 不依赖重跑次数。
- 题级归属: 124620 stored 与串行同为 279 但题集略异 (1614 记 Timeout 漏数 / 2066 记 pass 多数, 正负抵消); 冻结以 `serial_eval_394.json` 为准。2066/4870 fncall 格式跨 run 矛盾未决 (issue #158 追加)。
- 未执行可选 18 次 D2′-C 复核; 此后不再发 API 除非批准。

## 冻结基线 (#21)
- 权威 = **`docs/p0_val394_s0_frozen_baseline_20261202.md`** + `_lineage_20261202/serial_eval_394.json` (sha 43df532b…)。
- 串行权威 279/394; 失败拆分 partial 28 + zero 78 + no_coverage(TFE) 9 = 115; error_type PartialFailure 106 + TFE 9。
- **fncall 过判嫌疑** (issue #157/#158 追加): 2066 (4 run 全 stored pass, 串行稳定 TFE); 4870 (前后矛盾)。根因未定位; 9 TFE 部分归"不可判", 不进真实失败池。
- 复现: 见冻结文档 §3 (0 API, 串行, sha 6c3e5744)。

## 产物
- `docs/p0_stage1_val394_s0_baseline_20261202.md` (§0–§9)
- `outputs/rq3/p0_stage1_val395_s0/run_20261202_124620/{protocol,summary,bootstrap_ci}.json` + `responses/` (394)
- `_superseded/` (4 个被替代运行保留)
- Issues: #156 #157 #158

## 衔接
- Train790 扩容 + S1/S2 停止规则保留不动 (未执行)。
- 115 fail 池供 Evolver 机制研究。
