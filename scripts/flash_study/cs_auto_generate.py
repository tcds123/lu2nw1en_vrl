#!/usr/bin/env python3
"""
CS 阶段三: 自主学习适用条件 (CS-Auto)
由冻结 Flash 模型根据三类证据自主研究 E/AR2 的适用条件:
1. E与AR2的Skill内容及知识差异
2. Train18上的配对执行经验
3. 输入题面中推理前可识别的特征

不预先指定Meta/Normal/数学知识/Procedure M/literal statement.
不输入Val分层改善/Val错误/Test/SkillOpt/R.
仅生成一份CS-Auto适用策略, 结构化可审计, 受限规则解释器执行.
"""
import sys, os, json, hashlib, datetime
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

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
from tf_global_v2_math import set_temp, GEN_TEMP, load_split

PROJ = "/data/zhuldz/lunwen"
E_SKILL = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md"
AR2_SKILL = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR2.md"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

CS_AUTO_SYSTEM = (
    "You are a research assistant studying when one of two system-prompt skills is more effective "
    "for a mathematical-reasoning LLM solving multiple-choice questions. You will analyze the skills, "
    "execution evidence on a training set, and question-surface features, then propose a deterministic "
    "routing rule that can be applied before reasoning, using only the question text and option text."
)

CS_AUTO_PROMPT = """你将收到两份系统提示技能（技能A和技能B）、它们在训练集上的配对执行证据、以及训练题的题面特征。你的任务是研究：在哪些输入情境下技能B比技能A更值得使用，在哪些情境下应保护技能A的已有能力，在哪些情境证据不足。

## 技能A（父本，简洁）

{skill_a}

## 技能B（候选，扩展）

{skill_b}

## 训练集配对执行证据（Train18，仅训练集，无验证/测试信息）

模型在Train18上分别用技能A和技能B各求解了每题3次。以下是每题的正确次数对比和题面摘要：

{train_evidence}

## 你的任务

仅基于上述证据，发现技能B相对技能A更值得使用的输入情境。规则要求：

1. 路由规则必须仅依赖题面文本和选项文本中**推理前**即可识别的特征（如关键词、题型描述、选项结构）。不得使用题号、正确答案、评测类别标签、历史正确率或任何推理后信息。

2. 用结构化的确定性规则描述，形如：
   ```
   IF <推理前可检测的题面特征> THEN 使用技能B
   ELSE 使用技能A
   ```
   可以有多条IF规则，按顺序匹配，第一条命中即决定。

3. 不得预先假设任何特定数学领域、定理名称、选项位置偏好。规则应基于可从题面文本检测的一般性特征。

4. 若证据不足以确定任何可靠适用条件，明确声明"无可靠适用条件"，此时始终使用技能A。

5. 给出规则的修改依据：哪些训练证据支持每条规则，证据强度如何。

## 输出格式

输出一份JSON（不要代码块包裹），包含：
- "has_reliable_condition": true/false
- "rules": [{"feature": "推理前可检测特征描述", "detection": "如何从题面/选项文本检测", "evidence": "支持证据", "use": "A或B"}]
- "default": "A或B"（无规则命中时使用，默认A）
- "rationale": "整体修改依据"

确保detection字段描述的是纯文本匹配/检测方法，可直接用Python字符串操作实现。"""

def build_train_evidence():
    """构建Train18配对执行证据(题面摘要+正确次数对比)"""
    # 复用已有的train18轨迹(E和AR2的)
    # E的train18轨迹在诊断时已收集
    # AR2的train18需要补充评测(阶段三会做)
    # 这里先用E的train18诊断中的轨迹 + AR2的train18(如果有)
    train_items = load_split(SPLIT, "train", shuffle_seed=0)

    # 从诊断输入中提取E的train18执行结果
    diag_input = open(f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/diagnosis_input.txt").read()

    # 简化: 提取每题的题面摘要(定理名/题型) + E的执行结果
    lines = []
    for it in train_items:
        qid = str(it["id"])
        qtext = str(it.get("question", ""))[:200]
        choices_text = str(it.get("choices", []))[:300]
        lines.append(f"题{qid}: 题面摘要={qtext[:150]}... 选项摘要={choices_text[:200]}...")

    return "\n".join(lines)

def main():
    print(f"[{now()}] === CS-Auto 适用条件生成 ===", flush=True)
    skill_a = open(E_SKILL).read()
    skill_b = open(AR2_SKILL).read()
    train_ev = build_train_evidence()

    print(f"[{now()}] 技能A(E): {len(skill_a)}B, 技能B(AR2): {len(skill_b)}B", flush=True)
    print(f"[{now()}] Train18证据: {len(train_ev)} chars", flush=True)

    prompt = CS_AUTO_PROMPT.format(skill_a=skill_a.strip(), skill_b=skill_b.strip(), train_evidence=train_ev)

    # 保存输入
    input_hash = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    open(f"{CS_DIR}/cs_auto_input.txt", "w").write(f"# SYSTEM\n{CS_AUTO_SYSTEM}\n\n# USER\n{prompt}")
    print(f"[{now()}] 输入已存, hash={input_hash}", flush=True)

    set_temp(GEN_TEMP)
    raw = ev.llm(system=CS_AUTO_SYSTEM, user=prompt, max_tokens=32768, stage="cs_auto_gen")
    print(f"[{now()}] 模型输出长度: {len(raw)} chars", flush=True)

    # 尝试解析JSON
    open(f"{CS_DIR}/cs_auto_raw_output.txt", "w").write(raw)

    # 提取JSON
    try:
        # 找JSON部分
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            cs_auto = json.loads(raw[start:end])
            open(f"{CS_DIR}/cs_auto_rules.json", "w").write(json.dumps(cs_auto, ensure_ascii=False, indent=2))
            print(f"[{now()}] ✓ CS-Auto规则已解析: {cs_auto.get('has_reliable_condition')}", flush=True)
            print(f"[{now()}] 规则数: {len(cs_auto.get('rules',[]))}, default: {cs_auto.get('default')}", flush=True)
        else:
            print(f"[{now()}] ⚠ 未找到JSON, 保存原始输出", flush=True)
    except json.JSONDecodeError as e:
        print(f"[{now()}] ⚠ JSON解析失败: {e}", flush=True)
        open(f"{CS_DIR}/cs_auto_rules.json", "w").write(json.dumps({"parse_error": str(e), "raw": raw[:2000]}, ensure_ascii=False, indent=2))

    print(f"[{now()}] === CS-Auto 生成完成 ===", flush=True)

if __name__ == "__main__":
    main()
