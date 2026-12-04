# Pro/GLM SkillOpt 0-API 前置核实 + 公平口径绕过 (2026-12-03)

## 触发
Phase A Pro S₀ 完成, 转 Phase B SkillOpt。核对 `memory/xmodel-skillopt-ready-20261202.md` 声称的
config/split 产物 —— **该 memory 有多处与实际代码/磁盘不符**, 本文件据实纠正并给出可运行的 0-API 绕过方案。

## 纠正: memory xmodel-skillopt-ready-20261202 的不实项
| memory 声称 | 实际 |
|---|---|
| `configs/appsplus/default_pro.yaml` / `default_glm.yaml` 存在 | **不存在** (configs/appsplus/ 无此目录) |
| `data/appsplus_capped_seed42_valfix/` (train=80/val=394/test=2765) 存在 | **不存在** (从未落盘) |
| SkillOpt 加载 train=80 | ratio 自 data/v1 实际得 **train=790/val=395/test=2765**, 与冻结 full split **逐题 id 完全一致** (已验证) |
| sel=99 = val 前 99 | 真实 split 无 valfix 物化; 需走 boltonsplit |

> 真 config 在 `baselines/skillopt/configs/appsplus/default.yaml` (ratio, data_path=data/v1, train_size=0→790, limit=0 即不截断)。

## 关键发现: SkillOpt 实际训练范围是 790 (含 5 坏题), 非 785
- `train_size=0` → trainer 用 `get_train_size()` = full ratio train = **790** (含坏题 1333/5199/5743/6090/7413)。
- 这**破坏公平口径**: 三方法须共用 Train785 (= S₀ runner 口径, 排除 BAD_IDS)。
- 截断风险: SkillOpt `build_train_batch` = shuffle 后取 `[:batch_size]`, 多 epoch 覆盖全部 790; 不是确定性 train80 截断, **是"全程 790"**。其中 train 文件序 idx? 含 1 道坏题 (full train[0:80] 含 1 坏题)。

## 0-API 绕过 (公平 + 不截数据): boltonsplit
- 新建 `scripts/xmodel_skillopt_prep_boltonsplit.py`:
  - 从冻结 full seed42 split 去除 `BAD_IDS` → `data/appsplus_seed42_boltonsplit/{train,val,test}/items.json`, **保序**。
  - 实测: **train=785 / val=394 / test=2765**, dropped = train 5 + val 3011, val 首题序 = 原序 (2009/2039/4199)。
- SkillOpt `split_mode=split_dir` + `split_dir=boltonsplit` → loader 实测 **train=785 val=394 test=2765, train_size=785**。
  → 即 SkillOpt 在**完整 Train785** 上优化 (不缩样本, 符合指令 #5/#6), 且与 S₀/后续配对同 id 集。
- 朴素 ratio (data/v1) 等价库内 full split (id 完全一致), 可作为同 split 不靠外盘的备用。

## 已有可运行基础设施 (无需新建)
- `scripts/xmodel_skillopt_launch.py` (Pro/GLM SkillOpt launcher, path B): 从 models_aimp.local.yaml 注入 key/route env + 装 BudgetGuard hook (`qb.set_budget_hook`, 每次真实 HTTP attempt 前 `guard.reserve`), 校验 proposal APPROVED, runpy 跑 skillopt `scripts/train.py`。**已具备** key 注入 + 预算封顶 (memory 说"无 BudgetGuard"是错的——那是旧信息, launcher 已重写)。
- 已批准 proposal (整轮授权): `outputs/rq3/xmodel_budget_20261202/budget_xmodel_pro_skillopt.json` cap=3800, `..._glm_skillopt.json` cap=3800 (est 2905 calls, x1.3 retry margin)。

## 仍需补齐 (0-API, 待做)
1. per-model config: 基于 `baselines/skillopt/configs/appsplus/default.yaml` 派生 **model 字段** + **split_dir=boltonsplit** + **sel/test 不动 Test**. (xmodel_skillopt_launch 通过 passthrough 传 `--config`; config 里设 target/optimizer 后端=env qwen_chat)
2. 确认 SkillOpt 的 val selection 用 val394 哪一段 (sel_env_num vs limit); 与协议文档"Val 前 99"对齐, 或据实报告用了全 val394 选。
3. 0-API dry-run: 用 boltonsplit config `eval_only` 1 题 (无 key→401/403 即证通路), 不花有效 API。

## 安全 / 公平
- 0 有效 API (仅 loader/oracle 本地 exec 与鉴权失败探测)。
- 不改冻结 split / 旧 capped dir / Test。GLM SkillOpt 待 #168 协议分歧解决后并行。
- 关联: [[xmodel-skillopt-ready-20261202]] (需据本文件纠正), [[xmodel-phaseA-s0-launch-20261202]], [[pro-s0-val394-result-20261203]]
