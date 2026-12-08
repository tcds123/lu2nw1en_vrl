# GLM S₀ thinking-off 新基线 — Train785 完成 (2026-12-06)

## 口径
- 模型: glm-5.2 (aimpapi 网关), **thinking-off** (chat_template_kwargs.enable_thinking=False)
  + 16384 max_tokens + 流式传输 (#182 content-starvation 修复后新基线)。
- split: `appsplus_seed42_boltonsplit`, train785 (排除 BAD_IDS {1333,5199,5743,6090,7413})。
- runner: `scripts/rq3_a_s0_train.py --train-n 785 --model glm-5.2 --stream 1 --max-tokens 16384
  --rpm 12 --burst 2 --workers 4 --thinking-off`, PID 18311。
- 产物: `outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json` (dict id->row)。

## 结果
- train rows = 785/785
- agent_ok = 785 (**infra = 0**, 全量合法)
- **hard_pass = 459/785 = 0.5847**

## 编排联动
- Train 完成后 driver (`scripts/_overnight_driver.sh`) 自动启动 Val394 (PID 69277, rpm 12, thinking-off)。
- 阶段链: Train785 ✅ → Val394 → SkillOpt(20步) → 失败池 → net_gate Evolver。
- (当夜巡检见 `memory/_inprogress_20261204.md`。)

## Val394 (2026-12-06 20:22 完成)
- val rows = 394/394, agent_ok = 394 (**infra = 0**), **hard_pass = 227/394 = 0.5761** (全 394 口径)。
- Val 完成后编排自动启动 SkillOpt (PID 78483): launch log 确认 `[stream]` → `[thinking-off] installed` → `[budget] cap=3800`,
  #182 与 S₀ 同口径。out_root `outputs/skillopt_appsplus_glm-5.2_20261206_202150`。

## SkillOpt (2026-12-07 01:21 完成, 20 步)
- **最终 best selection hard = 0.5354** (step15 accept 0.5354 后 step16-20 全 reject)。budget ~3100/3800。
- 产物 `outputs/skillopt_appsplus_glm-5.2_20261206_202150/`: `summary.json` + `best_skill.md`。
- best 轨迹 (selection hard): step8 0.4848 → step9 0.4949 → step15 0.5354 (之后保持)。

## 失败池 (net_gate 契约)
- `[fail] 合法失败池 (agent_ok & pass>=0 & hard0): 326` → `glm_train_fail_pool.json`。干净池 326/785 (≈41.5% hard_pass → 59.5% 失败)。

## net_gate Evolver (2026-12-07 重启 PID 64337)
- 首启崩溃 (Issue #183: cache list/dict 形态错配), 已修 `tf_skill_optimizer_appsplus.py` L1345-55 `_load_cache_as_dict` + 写 `_test_split_placeholder.json={}`。
- 重启后通过 D5 重建进入迭代, `--train-n 70 --iters 3 --g 4 --rpm 10 --burst 2 --net_gate 1 --covering 1`。
- 详见 `docs/phase2_issues_202611.md` #183, 巡检 `memory/_inprogress_20261204.md` #13。

## 后续
- net_gate Evolver 3 iter → 冻结 best skill。
- 三方法最终比较统一在 Val394 + 正式 Test (冻结后) 口径 (task #32)。
