# GLM-5.2 (#27/#19) train S₀ 基建失败补跑 — 2026-11-30 起, 12-01 结束

**状态**: **已结束 (2026-12-01 用户裁决: 停止补跑, 不再同配置 refill, 不改冻结配置)**
引擎: `data/offline/rq3_engine/refill_one.sh` (v2) + `scripts/rq3_a_refill.sh`; 1 API 请求/次, RPM 12, workers 2 冻结不变。
日志: `outputs/rq3/glm-5.2/refill_engine4.log`, `refill_engine.tsv`, 单题 `refill_engine_<id>.log`。

## 最终口径 (80 题, train[:80] seed42 capped split)

| 类别 | n | 说明 |
|---|---|---|
| 有效通过 | 45 | 全部 `interview` 难度 (43 → 45: 补跑中 **262** (291 s) 与 **5435** (98 s) 两题 RECOVERED, 其余 26 题 600 s 外框 rc=143 判 infra) |
| 有效失败 (legal) | 9 | 1430 3516 5089 5395 5449 5987 6911 6968 7205 |
| 基础设施失败 | 26 | 194 362 560 864 1052 2295 2303 2313 2591 2760 3113 3324 3618 3816 4497 4525 4566 5554 5698 5743 6563 6894 6937 7128 7166 7379 |
| 合计 | **80** | ✅ 45+9+26=80 |

- **有效评测 54 / 基础设施失败 26 / 覆盖率 54/80 = 67.5%**
- `s0_summary.json` 曾被子单题 `--only-ids` 运行覆盖 (train_n=1), 已由 `scripts/glm_s0_finalize.py`
  从 cache 重算 (0 API), 含断言 `45+9+26=80` 与 fail pool 全部 `agent_ok is True and hard==0`。
- 训练侧缺 32.5% **与 Pro test 缺口不可类比**: 训练题缺失只削弱失败池采样面, 不改变评测口径/分母。

## 9 道 legal 失败的构成 (2026-11-30 更正, 见 p1-5 §3.4)

- **7 道 `class Solution` NameError**: 1430 3516 5395 5449 5987 6911 7205 (fn-call 路由)
- **2 道 stdin 输出格式**: 5089 (精度 47052.10714286 vs …857), 6968 (tab vs space)
⟹ 训练池 legal 失败以**接口自包含失败**为主体, 与 Pro 池同构。

## 冻结参数 (不可更改)

model glm-5.2, base https://aimpapi.midea.com/t-aigc/aimp-glm/v1, max_tokens 16384, temp 0,
stream false, thinking server_default, g=4, iters=3, num_exp=3, max_pool=12, train_n=21, val 100, test 2675。

## 待办与裁决结果

- [x] engine4 完成 → 最终 45/9/26 (不再是 43/9/28)
- [x] legal fail pool 路径: 只取 `agent_ok is True and hard==0` 的 9 道; 不用其它 train 题替代, 不手工写经验
- [x] 加 Evolver fail pool `agent_ok is True` 硬断言
- [ ] **#19 阻塞点 (已定位并修复包装层, 见 Issue #145)**: 生产 fail pool 只按 `hard==0` 取、不看 `agent_ok`
      → 26 道 train infra 与 34 道 val infra 会被当失败/进分母。已在 `scripts/rq3_b_train_arm1.py` 加分层:
      train 派生 cache 只留 54 道 `agent_ok=True` (45 pass + 9 legal fail), 断言 fail pool 合法;
      val 门控列表只留 66 道 (48 pass → baseline 48/66 = 0.7273)。
- [ ] **#19 待用户确认**: (a) 诊断池 = 9 道 legal fail 还是 21 道 (9 + 12 pass 对照; 冻结表写 21);
      (b) test S₀ cache 全量 2765 是否已产出 (`rq3_b_train_arm1.py` 缺则 rc=3 BLOCKED);
      (c) 本轮不新增付费请求 ⟹ Evolver 未启动。
