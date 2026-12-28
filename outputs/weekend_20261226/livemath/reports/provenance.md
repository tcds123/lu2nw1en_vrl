# 资产溯源 (provenance)

生成: 2026-12-25 21:44:47

## 技能谱系

| 臂 | 技能路径 | SHA-8 | 大小 |
|---|---|---|---|
| EvolverParent_val | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md` | 37d2bfcc | 1823B |
| AR1_val | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md` | 2071eb06 | 6953B |
| AR2_val | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md` | 7834a8b7 | 7485B |
| EvolverParent_test | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md` | 37d2bfcc | 1823B |
| AR1_test | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md` | 2071eb06 | 6953B |
| AR2_test | `/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md` | 7834a8b7 | 7485B |

## 评测协议

- 统一口径: unified_eval_3arm.py
- split: val53 (shuffle_seed=0), test106 (shuffle_seed=0)
- k=3, budget=32768, thinking=on, route=flash
- 晋升规则: n_pass > parent (strict integer, /159)
- bootstrap: seed=42, n_boot=10000
- 截断: 从 samples.jsonl finish_reason==length 重建

## 数据文件

- EvolverParent_val: /data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolve_v2/EvolverParent_val53_32768.jsonl (53行)
- AR1_val: /data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl (53行)
- AR2_val: /data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/evolve_v2/AR2_val53_32768.jsonl (53行)
