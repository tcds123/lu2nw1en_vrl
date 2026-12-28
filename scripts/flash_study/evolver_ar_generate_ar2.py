#!/usr/bin/env python3
"""
Evolver-AR AR2 备用候选生成 (仅 AR1 未晋升时启用)
从原始父本 E 重新出发, 复用 Train18 诊断, 用任务书 §3.3 指定的修订 prompt.

关键: 不继承 AR1 的技能, 不手工加 Procedure M 门槛/固定选项偏好/80%预算强制作答.
"""
import sys, os, json, hashlib, datetime
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

# 加载 Flash API 环境 (从 yaml 读 key, 等价 source flash_env.sh)
if not os.environ.get("QWEN_CHAT_API_KEY"):
    import yaml
    _cfg = yaml.safe_load(open("/data/zhuldz/lunwen/configs/models_aimp.local.yaml"))
    os.environ["QWEN_CHAT_API_KEY"] = _cfg["providers"]["deepseek-v4-flash"]["api_key"]
    os.environ["QWEN_CHAT_BASE_URL"] = "https://aimpapi.midea.com/t-aigc/llm-openai-api"
    os.environ["QWEN_CHAT_MODEL"] = "deepseek-v4-flash"
    os.environ["QWEN_CHAT_AIGC_USER"] = "zhuldz"
    os.environ["QWEN_CHAT_MAX_RPM"] = "15"
    os.environ["QWEN_CHAT_BURST"] = "2"
    os.environ["QWEN_CHAT_TIMEOUT_SECONDS"] = "1800"
    os.environ["QWEN_CHAT_ENABLE_THINKING"] = "false"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0.3"

os.environ["TF_CAPTURE_REASONING"] = "1"
os.environ["TF_RUN_ONE_MAX_TOKENS"] = "32768"
os.environ["TF_RUN_ONE_TIMEOUT"] = "1800"

import skill_evolver_math_f as ev
from tf_global_v2_math import set_temp, GEN_TEMP

PROJ = "/data/zhuldz/lunwen"
PARENT_SKILL = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md"
DIAG_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/diagnosis_output.txt"
OUT_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 任务书 §3.3 指定的修订 prompt
AR2_REVISE_SYSTEM = (
    "You are an expert System-Prompt Engineer for a mathematical-reasoning LLM solving theorem-level "
    "multiple-choice questions (LiveMathematicianBench). You will revise an existing skill based on a "
    "diagnosis of the model's execution traces on a training set."
)

AR2_REVISE_PROMPT = """你将收到当前完整技能、模型在训练任务中的作答证据和对这些证据的诊断。先核查诊断与实际记录是否一致，区分已有规则错误、规则缺失、规则冲突、未能执行和证据不足。找出最值得修订的一个主要问题，说明哪些成功行为应保留。用足以解决该问题的修改范围更新技能，优先保留已有有效内容。必要时可以纠正、删除、增补、合并、重排章节或全文重写。允许保留具体且可迁移的解题策略，不将未经核实的推测写成普遍规则，不记忆题号、答案或固定选项位置。若没有可信的新证据，可选择保持原技能。请分别给出简短的修改依据和一份可直接独立使用的完整技能。求解器只接收技能正文。

## CURRENT SKILL (the parent skill to revise, starting from E not AR1)

{parent_skill}

## DIAGNOSIS of the model's execution on the training set (Train18, reused from AR1's diagnosis)

{diagnosis}

## OUTPUT FORMAT

Output the full revised skill as a markdown document, starting with a single `#` title line. Do not wrap it in code fences. Do not include any commentary outside the skill text. End with a clear instruction to output the final answer as the single option label only."""

def main():
    print(f"[{now()}] === AR2 生成 (从父本 E 重新出发) ===", flush=True)
    parent_skill = open(PARENT_SKILL).read()
    diagnosis = open(DIAG_FILE).read()
    print(f"[{now()}] parent: {PARENT_SKILL} len={len(parent_skill)}B", flush=True)
    print(f"[{now()}] diagnosis: {DIAG_FILE} len={len(diagnosis)}B (复用 AR1 诊断)", flush=True)

    prompt = AR2_REVISE_PROMPT.format(parent_skill=parent_skill.strip(), diagnosis=diagnosis.strip())
    # 保存输入哈希
    input_hash = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    open(f"{OUT_DIR}/revise_AR2_input.txt", "w").write(f"# SYSTEM\n{AR2_REVISE_SYSTEM}\n\n# USER\n{prompt}")
    print(f"[{now()}] AR2 修订输入已存, prompt_hash={input_hash} len={len(prompt)}", flush=True)

    set_temp(GEN_TEMP)
    ar2_raw = ev.llm(system=AR2_REVISE_SYSTEM, user=prompt, max_tokens=32768, stage="ar2_revise")
    ar2 = ev.clean_skill(ar2_raw, fallback=parent_skill)

    ar2_path = f"{OUT_DIR}/candidate_AR2.md"
    open(ar2_path, "w").write(ar2)
    ar2_hash = hashlib.sha256(ar2.encode()).hexdigest()[:8]
    ar2_size = len(ar2)
    print(f"[{now()}] AR2 候选已存: {ar2_path} hash={ar2_hash} size={ar2_size}B", flush=True)

    # 与 AR1 对比
    ar1 = open(f"{OUT_DIR}/candidate_AR1.md").read()
    ar1_full = hashlib.sha256(ar1.encode()).hexdigest()
    ar2_full = hashlib.sha256(ar2.encode()).hexdigest()
    print(f"[{now()}] AR1 sha256={ar1_full[:16]} AR2 sha256={ar2_full[:16]} same={ar1_full==ar2_full}", flush=True)

    # diff
    import difflib
    diff = list(difflib.unified_diff(parent_skill.splitlines(keepends=True),
                                     ar2.splitlines(keepends=True),
                                     fromfile="parent_37d2bfcc", tofile=f"AR2_{ar2_hash}", n=1))
    open(f"{OUT_DIR}/diff_AR2_vs_parent.txt", "w").write("".join(diff))
    print(f"[{now()}] diff 已存 ({len(diff)} lines)", flush=True)
    print(f"[{now()}] === AR2 生成完成 ===", flush=True)

if __name__ == "__main__":
    main()
