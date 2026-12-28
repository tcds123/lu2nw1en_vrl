#!/bin/bash
# Evolver-AR 阶段 E: 晋升候选 Test106×3 终评
# 用法: bash run_evolver_ar_stageE.sh <candidate_file.md> <arm_name>
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true
source scripts/flash_study/flash_env.sh

OUT=outputs/flash_thinking_study_20261216/evolve_v2
CAND_FILE="${1:?需要候选文件路径}"
ARM="${2:-AR}"

if [ ! -f "$CAND_FILE" ]; then
  echo "[$(date '+%H:%M:%S')] ⚠ 候选文件不存在: $CAND_FILE"
  exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Evolver-AR 阶段E: ${ARM} Test106×3 终评 ==="
echo "candidate: $CAND_FILE ($(wc -c < $CAND_FILE)B)"

# curl 鉴权
HTTP=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$QWEN_CHAT_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" -H "Authorization: Bearer $QWEN_CHAT_API_KEY" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Say OK"}],"max_completion_tokens":5,"stream":false}' \
  --max-time 30 2>&1)
echo "[$(date '+%H:%M:%S')] curl HTTP=$HTTP"
if [ "$HTTP" != "200" ]; then echo "⚠ API鉴权失败 中止"; exit 1; fi

# Test106 终评 (与父本/S0/SkillOpt 同口径: split=test, k=3, 32K, thinking=on, route=flash)
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm "${ARM}" --skill "$CAND_FILE" \
  --budget 32768 --k 3 --split test \
  --thinking on --route flash \
  --out "$OUT/${ARM}_test106_32768.jsonl" \
  --samples-out "$OUT/${ARM}_test106_32768.jsonl.samples.jsonl" \
  --trace-dir "$OUT/trace_${ARM}_test106" \
  --workers 15 \
  2>&1 | tee "$OUT/${ARM}_test106_eval.log"

echo "[$(date '+%H:%M:%S')] ${ARM} Test106 评测完成"
echo "DONE_STAGE_E" >> "$OUT/${ARM}_test106_eval.log"
