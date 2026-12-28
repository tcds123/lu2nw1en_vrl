
## 2026-12-28 离线研究（0 API）
- 报告: `APPSPLUS_FINAL_MECHANISM_AND_COMPLEMENTARITY.md`, `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md`
- 证据索引: `EVIDENCE_INDEX.md`；复现: `bash outputs/offline_20261228_appsplus/reproduce_all.sh`
- 数据 `data/`, 结果 `results_glm.json`, `results_crossmodel.json`, `out/`, 表 `tables/`, 协议审计 `harness_audit/`

## 2026-12-28 复核修订 (v2)
- 报告 1 已修订 (phi 公式/方向修正、等预算 Oracle Pass@2、harness_v2 判题协议验证、Test2206/1965、身份核验)
- 报告 2 已重写为 APPS-Plus 版 (`APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md`)；旧数学版 `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM_v1_superseded.md`
- 新增脚本: `crossmodel_appsplus.py`, `harness_v2.py`, `analysis_oracle559.py`; 新结果: `results_crossmodel_appsplus.json`, `results_harness_v2.json`, `results_oracle559.json`, `results_test2206_1965.json`, `identity_check.json`, `harness_v2_glm_rescore.csv`
- 作废: harness v1 (`analysis_harness.py`, `../../scripts/offline_harness_audit.py`, `out/harness_rescore.csv`, `harness_audit/`) 数字不再使用

## 2026-12-28 总控复核后补充 (v3；0 API)
- C0 最终统计与敏感性: `results_c0_final.json`（orig vs C0 配对，总 1626/1723/1768/1891）、`results_c0_sensitivity.json`、`tables/table_c0.tex`、`tables/table_c0_sensitivity.tex`
- 13 题参考解审计: `results_ref_audit.json`（`analysis_ref_audit.py`）
- Flash/Pro 收益分解: `results_flash_decomp.json`、`tables/table_flash_decomp.tex`
- Flash 预检: `FLASH_UNIFIED_APPSPLUS_PREFLIGHT.md`（首页 7 问）、`results_preflight_fixtures.json`
- 两份报告各新增末尾章节（报告 1 §8–§11；报告 2 §8）
