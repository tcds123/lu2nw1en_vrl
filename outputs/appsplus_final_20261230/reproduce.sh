#!/usr/bin/env bash
# Reproduce all APPS-Plus final closure deliverables (0 API calls, read-only on experiment ledgers).
# Usage: bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 stats_flash_c0.py        # -> stats_flash_c0.json      (Flash 4-arm panels, paired bootstrap + exact McNemar)
python3 stats_transitions.py     # -> stats_transitions.json   (S0->P->R/F transitions for GLM orig, GLM C0, Flash C0)
python3 extract_lineage.py       # -> lineage_flash.json, lineage_glm.json  (per-round pool/skill/distill lineage)
python3 ablation_preflight.py    # -> ablation_preflight.json  (pool-in-prompt audit + corrected cost block)
python3 build_matrix.py          # -> APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv (original Q01/Q02/Q03/Q13/Q14 + E01-E14)
python3 build_per_item.py        # -> per_item/per_item_2765_merged.csv, per_item/flash_c0_transitions_2765.csv
python3 build_states8.py         # -> states8_contributions.{csv,json}   (001-010 / 101-110 contributions)
python3 verify_p_identity.py     # -> p_identity_check.json              (P identity: file sha vs clause digest, FORM/EVO prompts)
echo "done. No model requests are made by this script."
