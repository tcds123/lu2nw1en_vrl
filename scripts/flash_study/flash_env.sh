#!/bin/bash
# Flash API 环境变量 (deepseek-v4-flash, 共享网关)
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
