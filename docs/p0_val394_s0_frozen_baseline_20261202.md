# P0 · Val394 S₀ 可复现基线 (冻结) — 2026-12-02

> 状态: **冻结**。本文件是从 stored responses **0 API 串行复判**得到的权威值, 可逐项复算。
> 取代 `run_20261202_124620/summary.json` 作为**题级归属**的权威 (该 run 的 stored 字段含并发抖动值, 见 §5)。

## 1. 权威数字

| 项 | 值 |
|---|---|
| 有效题数 | **394** (= 395 − 坏题 3011) |
| 串行通过 (hard) | **279 / 394 = 70.81%** |
| 95% CI (seed42, 10k bootstrap) | **[66.24%, 75.13%]** (沿用 run_20261202_124620/bootstrap_ci.json; 通过数同为 279) |
| 失败 | 115 |
| infra (agent_ok=False) | 0 |

## 2. 判定口径 (冻结)

- evaluator: `appsplus_eval_v2.evaluate_v2`, **sha `6c3e57449e07088969458dad09dc0993a97fa471e42d2866d9e5c9f1b99b1650`**
- 模式: **串行 (workers=1)**, `truncate=False`, **raw test_code** (dict→json.dumps), `starter_code=""`
- stdin 题在该模式下对同一 response 确定 (394×5 → 0 不稳, #157)。
- 输入 response 来自 `run_20261202_124620/responses/` (394 份; 与 113635/123056/124308 **字节级一致**, 首生成=终态)。
- 产物 (权威): `outputs/rq3/p0_stage1_val395_s0/_lineage_20261202/serial_eval_394.json`
  - 自身 sha256: `43df532b17bb5870337b243bde41b27b6facde159110351a1695a03abb90e663`
  - 字段: `id, route, hard, error_type, pass_rate, fail_reason` + `evaluator_sha, mode, source_run`。

## 3. 复现命令 (0 API)

```bash
cd /data/zhuldz/lunwen
python - <<'PY'
import json,sys,os
sys.path.insert(0,"rl/train/verl1/skill_evolution")
import appsplus_eval_v2 as V
base="outputs/rq3/p0_stage1_val395_s0"
items={str(it["id"]):it for it in json.load(open("/data/zhuldz/skillopt/data/appsplus_capped_seed42/val/items.json"))}
ps=n=0
for f in os.listdir(f"{base}/run_20261202_124620/responses"):
    o=json.load(open(f"{base}/run_20261202_124620/responses/{f}"))
    it=items[str(o["id"])]; tc=it["test_code"]; tc=tc if isinstance(tc,str) else json.dumps(tc)
    ev=V.evaluate_v2(o["response"],tc,str(it.get("question","")),starter_code="",truncate=False)
    n+=1; ps+=int(bool(ev["hard"]))
print(ps,"/",n)
PY
# 期望: 279 / 394
```

发请求的前提 (若将来 --run): `--budget-cap>0` 或 APPROVED `--budget-proposal`; 否则拒启 (#20)。

## 4. 失败分布 (串行权威, 题级)

| 路由 | 题数 | pass | 失败 |
|---|---|---|---|
| stdin | 337 | **264** | 73 |
| fncall_cls | 45 | **5** | 40 (1 实质失败形态 + 9 TFE 中一部分) |
| fncall_def | 12 | **10** | 2 |
| 合计 | 394 | **279** | 115 |

**覆盖率拆分** (串行): partial (0<pr<1) **28** + zero_coverage (pr=0) **78** + no_coverage (TFE/−1) **9** = 115。
error_type: PartialFailure **106** + TestFormatError **9** (无 stored 时代的 1 道 stdin Timeout — 串行下已不现)。

> 注: 与早期 memory 里程碑 (fail_coverage 83/3) 不同, 原因是串行复判把若干 stored 的过判/超时错误逐题更正, 详见 §5 与 issue #157/#158 追加。

## 5. 与 stored run 的差异 (为何以本文件为权威)

124620 stored 与串行同为 279, 但**题集不同**:
- **stdin 并发超时假失败** (串行 5/5 pass, stored 落 Timeout): 1614 (仅在 124620/123056/124308 偶发), 以及 1476/2320/5400/7067 在部分 run 落 Timeout → 宿主负载抖动 (#157), 非语义。
- **fncall 过判嫌疑** (stored pass 但串行 TFE): **2066** (4 个 run 全 stored pass=1.0, 串行 TFE, 可复现 pair0 StdoutParseError); **4870** (113635/123056 pass, 124308/124620 TFE)。**同 sha 同 response 前后不一致 → 过判; 根因未定位** (issue #157/#158 追加)。

## 6. 披露与边界

- **累计超范围 API**: 1,321 调用 / 3,647,980 tokens (单次 295 / 822,874), 见 issue #20 / 基线文档 §4。
- **fncall harness / 过判 (9 TFE 部分) 不可判**, 不计入真实失败池; fncall 路径契约待下一阶段重定。
- 不据 Test 表现选训练题/写 Skill/调门控/挑算法版本; Val115 不进训练池。
