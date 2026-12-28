#!/usr/bin/env bash
# One-shot reproduction of the 2026-12-28 offline study (0 API calls, no network).
# Rebuilds every table/JSON from the frozen artifacts in outputs/.
set -euo pipefail
cd "$(dirname "$0")"
python3 build_datasets.py            # data/*.csv  from TEST_EVAL + weekend journals
python3 tokens.py                    # data/token_usage.csv
python3 analysis_glm.py              # results_glm.json + out/analysis_glm.txt
python3 analysis_q1.py               # out/q1_decomposition.json
python3 analysis_crossmodel.py       # results_crossmodel.json (math-line appendix; NOT APPS-Plus) [deprecated as evidence]
python3 crossmodel_appsplus.py       # APPS-Plus Flash/Pro: data/flash2765_arms.csv, data/pro2765_arms.csv, results_crossmodel_appsplus.json
python3 analysis_oracle559.py        # equal-budget oracle Pass@2 + state matrices + replay (results_oracle559.json)
# C0 harness v2 (chroot jail, D5 semantics; ~20s refs + ~2min rescore of 4 arms x 291)
python3 harness_v2.py > out/harness_v2_refs.log
# NOTE: analysis_harness.py and ../../scripts/offline_harness_audit.py (harness v1) are deprecated (defective); ar chives only
# Meta/Normal gain decomposition + Paper tables
python3 - <<'PY'
import json, sys
sys.path.insert(0,'.')
import crossmodel_data as C
S=C.samples(); META=set(str(x) for x in json.load(open('/data/zhuldz/lunwen/outputs/flash_thinking_study_20261216/meta_set.json')))
def ta(d): return {q: 1.0 if max(v.values())>0 else 0.0 for q,v in d.items()}
out={}
for panel,arms,pairs in [('flash106',S['flash106'],[('SkillOpt','S0'),('Evolver','S0'),('R','S0'),('R','SkillOpt')]),('pro106',S['pro106'],[('SkillOpt','S0')])]:
    for x,y in pairs:
        a=ta(arms[x]); b=ta(arms[y]); m=[q for q in a if q in META]; n=[q for q in a if q not in META]
        gm=sum(a[q]-b[q] for q in m); gn=sum(a[q]-b[q] for q in n)
        out[f'{panel}:{x}-{y}']={'meta_diff_pp': gm/len(m)*100, 'normal_diff_pp': gn/len(n)*100, 'meta_share_of_gain': gm/(gm+gn) if gm+gn else float('nan')}
json.dump(out, open('out/meta_gain_decomp.json','w'), indent=1)
PY
echo "reproduce_all done"
# --- 2026-12-28 post-review additions (task: C0 final stats, 13-item ref audit, sensitivity, Flash decomposition, preflight fixtures)
python3 analysis_ref_audit.py      # results_ref_audit.json (13 reference failures + independent controls)
python3 analysis_c0_final.py       # results_c0_final.json + out/c0_final.txt (orig vs C0 paired stats; AR1 vs S0/A0/A0fix/SkillOpt/A1)
python3 analysis_c0_sensitivity.py # results_c0_sensitivity.json + tables/table_c0.tex + tables/table_c0_sensitivity.tex
python3 analysis_flash_decomp.py   # results_flash_decomp.json + tables/table_flash_decomp.tex (Flash/Pro gain by interface)
python3 preflight_fixtures.py      # results_preflight_fixtures.json (synthetic fixture checks for Flash preflight)
