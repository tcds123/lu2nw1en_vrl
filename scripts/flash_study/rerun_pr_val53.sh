#!/bin/bash
# P/R Val53 评测重跑 (修复 API key 缺失问题)
set -uo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

# ── Flash API 环境变量 ──
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('/data/zhuldz/lunwen/configs/models_aimp.local.yaml'))['providers']['deepseek-v4-flash']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="deepseek-v4-flash"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_RPM="15"
export QWEN_CHAT_BURST="2"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TEMPERATURE="0.3"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="32768"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"

OUT=outputs/flash_thinking_study_20261216/evolve_v2
P_SKILL=outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md
R_SKILL=outputs/flash_thinking_study_20261216/evolve_v2/candidate_anti_override.md

echo "[$(date '+%H:%M:%S')] API key len=${#QWEN_CHAT_API_KEY} base=$QWEN_CHAT_BASE_URL model=$QWEN_CHAT_MODEL"

# ── 先 curl 验证 API 鉴权 ──
echo "[$(date '+%H:%M:%S')] curl 验证 API..."
HTTP=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$QWEN_CHAT_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $QWEN_CHAT_API_KEY" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Say OK"}],"max_completion_tokens":5,"stream":false}' \
  --max-time 30 2>&1)
echo "[$(date '+%H:%M:%S')] curl HTTP=$HTTP"
if [ "$HTTP" != "200" ]; then
  echo "[$(date '+%H:%M:%S')] ⚠ API 鉴权失败 (HTTP=$HTTP), 中止"
  exit 1
fi
echo "[$(date '+%H:%M:%S')] ✓ API 鉴权通过, 启动 P/R 评测"

# ── 清理旧的 0 分结果 ──
rm -f "$OUT/P_val53_32768.jsonl" "$OUT/R_val53_32768.jsonl"
rm -f "$OUT/P_val53_32768.jsonl.samples.jsonl" "$OUT/R_val53_32768.jsonl.samples.jsonl"
rm -rf "$OUT/trace_P_val53_32768" "$OUT/trace_R_val53_32768"

# ── 启动 P (SkillOpt 赢家) Val53 ──
nohup python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm P --skill "$P_SKILL" \
  --budget 32768 --k 3 \
  --split val --thinking on --route flash \
  --out "$OUT/P_val53_32768.jsonl" \
  --trace-dir "$OUT/trace_P_val53_32768" \
  --samples-out "$OUT/P_val53_32768.jsonl.samples.jsonl" \
  > "$OUT/P_val53_eval.log" 2>&1 &
PID_P=$!
echo "[$(date '+%H:%M:%S')] P eval PID=$PID_P"

# ── 启动 R (anti-override 候选) Val53 ──
nohup python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm R --skill "$R_SKILL" \
  --budget 32768 --k 3 \
  --split val --thinking on --route flash \
  --out "$OUT/R_val53_32768.jsonl" \
  --trace-dir "$OUT/trace_R_val53_32768" \
  --samples-out "$OUT/R_val53_32768.jsonl.samples.jsonl" \
  > "$OUT/R_val53_eval.log" 2>&1 &
PID_R=$!
echo "[$(date '+%H:%M:%S')] R eval PID=$PID_R"

echo "$PID_P $PID_R" > "$OUT/eval_pids.txt"
echo "[$(date '+%H:%M:%S')] P/R 评测已启动, 等待完成..."
wait $PID_P $PID_R
echo "[$(date '+%H:%M:%S')] P/R 评测都已完成"

# ── 结果 ──
python3 -I -c "
import json,random
P={r['id']:r for r in [json.loads(l) for l in open('$OUT/P_val53_32768.jsonl') if l.strip()]}
R={r['id']:r for r in [json.loads(l) for l in open('$OUT/R_val53_32768.jsonl') if l.strip()]}
common=sorted(set(P)&set(R))
pp=[P[i]['pass_rate'] for i in common]; rp=[R[i]['pass_rate'] for i in common]
print(f'P (SkillOpt): mean={sum(pp)/len(pp):.4f} 正确={sum(P[i][\"n_pass\"] for i in common)}/159')
print(f'R (anti-ov):  mean={sum(rp)/len(rp):.4f} 正确={sum(R[i][\"n_pass\"] for i in common)}/159')
d=[R[i]['pass_rate']-P[i]['pass_rate'] for i in common]
mean=sum(d)/len(d)
rng=random.Random(42); boots=[sum(d[rng.randrange(len(d))] for _ in range(len(d)))/len(d) for _ in range(10000)]
boots.sort(); lo=boots[int(0.025*10000)]; hi=boots[int(0.975*10000)]
print(f'R-P: Δ={mean:+.4f} [{lo:+.4f},{hi:+.4f}]')
save=[i for i in common if R[i]['n_pass']>P[i]['n_pass']]
regress=[i for i in common if R[i]['n_pass']<P[i]['n_pass']]
print(f'救回={len(save)} 回退={len(regress)}')
"
