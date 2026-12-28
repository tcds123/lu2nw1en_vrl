#!/usr/bin/env python3
"""
Evolver-AR Append 消融对照 (任务书 §4)
对照 = E + 末尾追加条款 (仅允许追加, 不修改/删除/移动已有内容).
用晋升版相同的 E、训练证据、诊断文本、编辑模型、解码和生成预算, 仅改变编辑权限.

验证: 原文前缀和追加内容, 不能顺手改写父本.
"""
import sys, os, json, hashlib, datetime, difflib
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

import skill_evolver_math_f as ev
from tf_global_v2_math import set_temp, GEN_TEMP

PROJ = "/data/zhuldz/lunwen"
PARENT_SKILL = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md"
DIAG_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/diagnosis_output.txt"
OUT_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

APPEND_SYSTEM = "You are an expert System-Prompt Engineer for a mathematical-reasoning LLM solving theorem-level multiple-choice questions (LiveMathBench)."

APPEND_PROMPT = """你将收到当前完整技能、模型在训练任务中的作答证据和对这些证据的诊断。保持父本全部原文和顺序，只允许在末尾新增具体、可执行的条目。不要修改、删除、移动已有内容。若无可信新增内容可保持原文。

## CURRENT SKILL (keep ALL of this unchanged, only append at the end)

{parent_skill}

## DIAGNOSIS

{diagnosis}

## OUTPUT FORMAT

Output the full skill (original text unchanged + new appended items at the end) as a markdown document. Do not wrap in code fences."""

def main():
    print(f"[{now()}] === Append 消融对照生成 ===", flush=True)
    parent = open(PARENT_SKILL).read()
    diag = open(DIAG_FILE).read()

    prompt = APPEND_PROMPT.format(parent_skill=parent.strip(), diagnosis=diag.strip())
    open(f"{OUT_DIR}/revise_Append_input.txt", "w").write(f"# SYSTEM\n{APPEND_SYSTEM}\n\n# USER\n{prompt}")

    set_temp(GEN_TEMP)
    raw = ev.llm(system=APPEND_SYSTEM, user=prompt, max_tokens=32768, stage="ar_append")
    append_skill = ev.clean_skill(raw, fallback=parent)

    # 验证: 原文前缀保留
    parent_stripped = parent.strip()
    append_stripped = append_skill.strip()
    if append_stripped.startswith(parent_stripped):
        print(f"[{now()}] ✓ 原文前缀保留", flush=True)
    else:
        print(f"[{now()}] ⚠ 原文前缀未完整保留 (可能改写父本)", flush=True)
        # 记录差异
        diff = list(difflib.unified_diff(parent.splitlines(keepends=True), append_skill.splitlines(keepends=True), n=1))
        open(f"{OUT_DIR}/diff_Append_vs_parent.txt", "w").write("".join(diff))

    out_path = f"{OUT_DIR}/candidate_Append.md"
    open(out_path, "w").write(append_skill)
    sha = hashlib.sha256(append_skill.encode()).hexdigest()[:8]
    size = len(append_skill)
    print(f"[{now()}] Append 候选: {out_path} sha={sha} size={size}B", flush=True)

    # 与父本对比
    parent_sha = hashlib.sha256(parent.encode()).hexdigest()[:8]
    print(f"[{now()}] 父本 sha={parent_sha} Append sha={sha} same={parent_sha==sha}", flush=True)
    print(f"[{now()}] === Append 生成完成 ===", flush=True)

if __name__ == "__main__":
    main()
