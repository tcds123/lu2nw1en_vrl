#!/bin/bash
# Evolver-AR 阶段 D: 候选 Val53×3 评测 + 配对评价 + 晋升判定
# 用法: bash run_evolver_ar_stageD.sh [AR1|AR2]
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true
source scripts/flash_study/flash_env.sh

OUT=outputs/flash_thinking_study_20261216/evolve_v2
AR_DIR=outputs/flash_thinking_study_20261216/evolver_ar
CAND="${1:-AR1}"
CAND_FILE="$AR_DIR/candidate_${CAND}.md"

if [ ! -f "$CAND_FILE" ]; then
  echo "[$(date '+%H:%M:%S')] ⚠ 候选文件不存在: $CAND_FILE"
  exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Evolver-AR 阶段D: ${CAND} Val53×3 评测 ==="
echo "candidate: $CAND_FILE ($(wc -c < $CAND_FILE)B)"

# curl 鉴权
HTTP=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$QWEN_CHAT_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" -H "Authorization: Bearer $QWEN_CHAT_API_KEY" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Say OK"}],"max_completion_tokens":5,"stream":false}' \
  --max-time 30 2>&1)
echo "[$(date '+%H:%M:%S')] curl HTTP=$HTTP"
if [ "$HTTP" != "200" ]; then echo "⚠ API鉴权失败 中止"; exit 1; fi

# 评测候选 Val53 (与父本同口径: split=val, k=3, 32K, thinking=on, route=flash)
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm "${CAND}" --skill "$CAND_FILE" \
  --budget 32768 --k 3 --split val \
  --thinking on --route flash \
  --out "$OUT/${CAND}_val53_32768.jsonl" \
  --samples-out "$OUT/${CAND}_val53_32768.jsonl.samples.jsonl" \
  --trace-dir "$OUT/trace_${CAND}_val53" \
  --workers 15 \
  2>&1 | tee "$OUT/${CAND}_val53_eval.log"

echo "[$(date '+%H:%M:%S')] ${CAND} Val53 评测完成, 开始配对评价..."
# 配对评价 + 晋升判定
python3 -I scripts/flash_study/evolver_ar_stageD_eval.py 2>&1 | tee -a "$OUT/${CAND}_val53_eval.log"
echo "[$(date '+%H:%M:%S')] === 阶段D完成 ==="
