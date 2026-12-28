#!/bin/bash
# Evolver-AR 阶段 A: 父本 (Evolver winner a650639fd7) Val53 基线重评
# 口径: unified_eval, split=val, shuffle_seed=0, k=3, 32K, thinking=on, route=flash
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true
source scripts/flash_study/flash_env.sh

OUT=outputs/flash_thinking_study_20261216/evolve_v2
PARENT=outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Evolver-AR 阶段A: 父本 Val53 基线 ==="
echo "parent: $PARENT ($(wc -c < $PARENT)B)"

# curl 鉴权
HTTP=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$QWEN_CHAT_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" -H "Authorization: Bearer $QWEN_CHAT_API_KEY" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Say OK"}],"max_completion_tokens":5,"stream":false}' \
  --max-time 30 2>&1)
echo "[$(date '+%H:%M:%S')] curl HTTP=$HTTP"
if [ "$HTTP" != "200" ]; then echo "⚠ API鉴权失败 中止"; exit 1; fi
echo "[$(date '+%H:%M:%S')] ✓ API鉴权通过"

python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm EvolverParent --skill "$PARENT" \
  --budget 32768 --k 3 --split val \
  --thinking on --route flash \
  --out "$OUT/EvolverParent_val53_32768.jsonl" \
  --samples-out "$OUT/EvolverParent_val53_32768.jsonl.samples.jsonl" \
  --trace-dir "$OUT/trace_EvolverParent_val53" \
  --workers 15 \
  2>&1 | tee "$OUT/EvolverParent_val53_eval.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === 阶段A完成 ==="
echo "DONE_STAGE_A" >> "$OUT/EvolverParent_val53_eval.log"
