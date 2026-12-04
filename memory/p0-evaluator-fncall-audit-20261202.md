# P0 收尾 · 评测契约缺陷审计 + D2′ 重做 + Test hash 核查 (2026-12-02, 0 API)

## 结论速览
1. **评测契约缺陷族** (Issue #153): 生产 `_evaluate_d5` 把全 stdin 题误送 fncall harness; 纯 stdin 字符串 → `StdinParseError`。
   参解假失败: train 7379/5395, val 3606/1843, test 4270/3225/5329; backend fncall: 3571/4870/5473/6775/6992; bad_ref: 1430。
   → **P0-1 Flash 历史完整性 "未闭合"**: v2 evaluator 重判已存 response (0 API) 后才可闭合。
2. **D2′ A–E 重做** (`docs/d2p_redo_20261202.md` + Issue #154): 严格口径下**题面/测试坏题 0 道** (除 1430 bad_ref);
   但 **stdin 失败一律不可判** — Pro val 8 fncall 可判/19 stdin 不可判/1 fncall 坏(6775); Pro train 3 可判/13 不可判/1 bad_ref;
   GLM train 6/3, GLM val 13/5。训练池真正可用失败样本 **6–8 道**, 不能支撑多失败归纳 → **数据规模假说未被否定** (S1(b))。
3. **Test contract 新 hash 核查**: oracle 源 sha256 `a5d40b7f…43c2`, RULES_HASH `e7a96b2aa6751b0c` (v1 路由规则未变);
   `contract_test_rerun.json` 结构 (stdin_fail 2471 中 2461 为 entry-guard artifact, 纯 stdin 10 道, fncall fail 29 道)
   **不能直接作坏题依据** (未跑参解), test 不用于选题; 最终确认前须 v2 重跑。
4. **停止规则 S1/S2 已预注册** (`docs/next_round_api_budget.md` §停止规则): 统计标准不变; "不显著" 永不构成否决。
5. **缓存复用依据固化**: `outputs/rq3/p0_3_val395_s0/rejudge_20261201_183452/protocol.json`; val 有效 394, 99 有效缓存, **新增 295**。

## 产物
- `docs/p0_evaluator_fncall_audit_20261202.md` (§1–§10)
- `docs/d2p_redo_20261202.md` + `outputs/rq3/d2p/redo_20261202.json`
- `outputs/rq3/p0_2_contract/train_new_non_eg_fails.json`, `.../test_hash_recheck` 未落盘 (**用产物结构统计 + oracle sha256 替代**)
- Issues: #153 (harness 缺陷), #154 (D2′/#151 口径更正)

## 下一步 (需用户授权)
- **必修**: evaluator v2 (`_evaluate_d5` stdin 路由优先 → fncall B/A/D/C 修复) + 新 RULES_HASH; 0 API 重判全部已存 response;
  然后才可发阶段 1 (val395 S₀: 295 新请求 + 99 缓存 v2 重判)。
- 阶段 3 扩容判据已在 S1 写入, v2 完成后阶段 2 delta 再决定;
- D2′-C 需新采样 (Pro train 6 residual × k≥3), 列入阶段 1+ 小预算。
