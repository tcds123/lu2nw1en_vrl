#!/usr/bin/env python3
"""
CS 路由执行器: 受限确定性规则解释器
根据 cs_auto_rules.json (CS-Auto) 或 cs_human_route (CS-Human) 在推理时选择 E 或 AR2.
不执行模型生成的任意Python代码, 只做文本特征匹配.
"""
import sys, os, json, re

PROJ = "/data/zhuldz/lunwen"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"

def detect_feature(question_text, choices_text, detection_spec):
    """受限文本检测: 只支持简单的关键词/子串匹配, 不执行任意代码.
    detection_spec 形如: '题面含XXX' 或 '选项含YYY' 或 '关键词:ZZZ'
    """
    combined = (question_text + " " + choices_text).lower()
    spec = detection_spec.lower()
    # 提取关键词(引号内或冒号后)
    keywords = re.findall(r'[：""]([^：""]+)[：""]', spec)
    if not keywords:
        keywords = [w.strip() for w in spec.split("含")[-1].split("、") if w.strip()]
    for kw in keywords:
        if kw and kw in combined:
            return True
    return False

def cs_auto_route(item, rules_path=f"{CS_DIR}/cs_auto_rules.json"):
    """CS-Auto 路由: 根据自主学习的规则选择E或AR2"""
    if not os.path.exists(rules_path):
        return "E"  # 默认父本
    rules = json.load(open(rules_path))
    if not rules.get("has_reliable_condition", False):
        return rules.get("default", "E")

    qtext = str(item.get("question", "")) + str(item.get("prompt", ""))
    choices_text = str(item.get("choices", []))

    for rule in rules.get("rules", []):
        use = rule.get("use", "A")
        detection = rule.get("detection", "")
        if detect_feature(qtext, choices_text, detection):
            return "AR2" if use == "B" else "E"
    return rules.get("default", "E")

def cs_human_route(item):
    """CS-Human 路由: meta-option文本检测"""
    sys.path.insert(0, f"{PROJ}/rl/train/verl1/skill_evolution/runf_lib")
    sys.path.insert(0, "/data/zhuldz/skillopt")
    from tf_global_v2_math import is_meta_item
    if is_meta_item(item):
        return "E"
    return "AR2"

def random_route(item, seed_instance, e_ratio=0.5):
    """Random 路由: 固定种子, E/AR2按比例随机"""
    import random
    rng = random.Random(seed_instance)
    return "E" if rng.random() < e_ratio else "AR2"

if __name__ == "__main__":
    # 测试
    sys.path.insert(0, f"{PROJ}/rl/train/verl1/skill_evolution/runf_lib")
    sys.path.insert(0, "/data/zhuldz/skillopt")
    from tf_global_v2_math import load_split
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)

    # CS-Human测试
    e_calls = sum(1 for it in val_items if cs_human_route(it) == "E")
    print(f"CS-Human: E={e_calls} AR2={len(val_items)-e_calls}")

    # CS-Auto测试(如有规则)
    if os.path.exists(f"{CS_DIR}/cs_auto_rules.json"):
        e_calls = sum(1 for it in val_items if cs_auto_route(it) == "E")
        print(f"CS-Auto: E={e_calls} AR2={len(val_items)-e_calls}")
    else:
        print("CS-Auto: 规则未生成")
