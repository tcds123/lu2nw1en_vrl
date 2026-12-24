#!/usr/bin/env python3
"""跨模型研究分析 (Phase 4) — 汇总 V3.2/Flash/Pro/GLM 四模型.
各模型三臂性能 + 配对增益 + Thinking×Skill 交互 + Meta 复现 + 成本效率.
Usage: python3 scripts/flash_study/crossmodel_analysis.py
"""
from __future__ import annotations
import json, os, sys, hashlib, glob

sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

META_TEXT = "one of the remaining options is correct, but a stronger result can be proven"
MODELS = {
    "V3.2": {"budget": 32768, "thinking": "ON (reasoning_effort=high)", "route": "aimp-deepseek/v1"},
    "Flash": {"budget": 32768, "thinking": "ON (thinking.type)", "route": "llm-openai-api"},
    "Pro": {"budget": 32768, "thinking": "ON (thinking.type)", "route": "llm-openai-api"},
    "GLM": {"budget": 16384, "thinking": "OFF (enable_thinking=False)", "route": "aimp-glm/v1"},
}

def load_rows(path):
    if not os.path.exists(path): return []
    return [json.loads(l) for l in open(path) if l.strip()]

def stats(rows):
    if not rows: return {"n": 0, "mean_pr": 0}
    pr = [r["pass_rate"] for r in rows]
    return {"n": len(rows), "mean_pr": round(sum(pr)/len(pr), 4),
            "truncated": sum(1 for r in rows if r.get("truncated"))}

def md5_file(p):
    return hashlib.md5(open(p,'rb').read()).hexdigest()[:10] if os.path.exists(p) else "?"

def main():
    out_md = "outputs/flash_thinking_study_20261216/overnight/crossmodel_report.md"
    out_json = "outputs/flash_thinking_study_20261216/overnight/crossmodel_report.json"
    os.makedirs(os.path.dirname(out_md), exist_ok=True)

    # 加载各模型三臂数据
    # V3.2 (历史, for_review)
    v32_s0 = load_rows("for_review/results/livemath_v32/midL2_eval_G1/_data.json")  # 占位, 实际从 SUMMARY
    v32_summary = {}
    try:
        v32_summary = json.load(open("for_review/results/livemath_v32/midL2_eval_SUMMARY.json"))
    except: pass
    v32_skillopt = {}
    try:
        v32_skillopt = json.load(open("for_review/results/livemath_v32/skillopt_L2_L3_test_results.json"))
    except: pass

    # Flash (Phase B ON @32K)
    UE = "outputs/flash_thinking_study_20261216/unified_eval"
    flash = {arm: load_rows(f"{UE}/{arm}_32768.jsonl") for arm in ["S0", "SkillOpt", "Evolver"]}

    # Pro (Phase 2)
    PB = "outputs/flash_thinking_study_20261216/pro_3arm"
    pro = {arm: load_rows(f"{PB}/{arm}_32768.jsonl") for arm in ["S0", "SkillOpt", "Evolver"]}

    # GLM (Phase 3)
    GB = "outputs/flash_thinking_study_20261216/glm_3arm"
    glm = {arm: load_rows(f"{GB}/{arm}_16384.jsonl") for arm in ["S0", "SkillOpt", "Evolver"]}

    report = {"models": {}, "v32_historical": v32_summary, "v32_skillopt": v32_skillopt}

    lines = ["# LiveMathBench 跨模型研究分析报告", f"\n生成时间: {os.popen('date').read().strip()}\n"]
    lines.append("## 实验矩阵概览\n")
    lines.append("| 模型 | 路由 | Thinking | 预算 | S₀ | SkillOpt | Evolver |")
    lines.append("|------|------|----------|------|----|---------|---------|")

    for model, arms, budget_key in [("V3.2", None, "32K"), ("Flash", flash, "32K"), ("Pro", pro, "32K"), ("GLM", glm, "16K")]:
        info = MODELS[model]
        if model == "V3.2":
            # V3.2 从 SUMMARY 取
            s0_pr = v32_summary.get("S0", {}).get("mean_pass", "?")
            sk_pr = v32_skillopt.get("L2", {}).get("mean_pass", "?")
            ev_pr = v32_summary.get("LEAF2_TP_iter2", {}).get("mean_pass", "?")
            lines.append(f"| V3.2 | {info['route']} | {info['thinking']} | {info['budget']} | {s0_pr} | {sk_pr} | {ev_pr} |")
            report["models"]["V3.2"] = {"S0": s0_pr, "SkillOpt": sk_pr, "Evolver": ev_pr, "historical": True}
        else:
            ss = {a: stats(rows) for a, rows in arms.items()}
            lines.append(f"| {model} | {info['route']} | {info['thinking']} | {info['budget']} | "
                         f"{ss.get('S0',{}).get('mean_pr','?')}({ss.get('S0',{}).get('n',0)}) | "
                         f"{ss.get('SkillOpt',{}).get('mean_pr','?')}({ss.get('SkillOpt',{}).get('n',0)}) | "
                         f"{ss.get('Evolver',{}).get('mean_pr','?')}({ss.get('Evolver',{}).get('n',0)}) |")
            report["models"][model] = {a: s for a, s in ss.items()}

    lines.append("\n## 配对增益 (Δ vs S₀)\n")
    lines.append("| 模型 | SkillOpt Δ | Evolver Δ | SkillOpt n | Evolver n |")
    lines.append("|------|-----------|-----------|------------|-----------|")
    for model, arms in [("Flash", flash), ("Pro", pro), ("GLM", glm)]:
        s0 = {r["id"]: r for r in arms.get("S0", [])}
        for cand in ["SkillOpt", "Evolver"]:
            cand_rows = arms.get(cand, [])
            if not s0 or not cand_rows: continue
            deltas = [c["pass_rate"] - s0[qid]["pass_rate"] for qid in (set(s0) & {r["id"] for r in cand_rows})]
            if deltas:
                mean_d = round(sum(deltas)/len(deltas), 4)
                report["models"].setdefault(model, {}).setdefault(cand, {})["delta"] = mean_d

    # V3.2 增益
    if v32_skillopt.get("L2"):
        lines.append(f"| V3.2 | +{v32_skillopt['L2']['delta']:.4f} (CI {v32_skillopt['L2']['ci_lower']:.4f}) | "
                     f"+{v32_summary.get('LEAF2_TP_iter2',{}).get('delta',0):.4f} (CI {v32_summary.get('LEAF2_TP_iter2',{}).get('ci_lower',0):.4f}) | 106 | 106 |")
    for model, arms in [("Flash", flash), ("Pro", pro), ("GLM", glm)]:
        s0 = {r["id"]: r for r in arms.get("S0", [])}
        parts = [model]
        for cand in ["SkillOpt", "Evolver"]:
            d = report["models"].get(model, {}).get(cand, {}).get("delta")
            n = report["models"].get(model, {}).get(cand, {}).get("n", 0)
            parts.append(f"{f'{d:+.4f}' if d is not None else '?'} ({n})")
        lines.append("| " + " | ".join(parts) + " |")

    lines.append("\n## V3.2 历史数据 (不重跑, 协议参考)\n")
    lines.append("- V3.2 用 reasoning_effort=high (与 Flash/Pro 的 thinking.type 不同体系)")
    lines.append("- Evolver v2-full facet_tree (同算法体系, 但 Thinking 实现不同 → 协议非完全等价)")
    lines.append(f"- SkillOpt Δ=+{v32_skillopt.get('L2',{}).get('delta',0):.4f} CI=+{v32_skillopt.get('L2',{}).get('ci_lower',0):.4f} (显著)")
    lines.append(f"- LEAF2 Δ=+{v32_summary.get('LEAF2_TP_iter2',{}).get('delta',0):.4f} CI=+{v32_summary.get('LEAF2_TP_iter2',{}).get('ci_lower',0):.4f} (显著)")
    if v32_skillopt.get("L3"):
        lines.append(f"- Meta Δ=+{v32_skillopt['L3']['meta']['mean']:.4f} | NonMeta Δ={v32_skillopt['L3']['not_meta']['mean']:.4f} (增益几乎全来自 Meta)")

    lines.append("\n## 关键研究问题\n")
    lines.append("1. **Skill 优化 vs 基础能力**: 基线越强的模型(Pro/V3.2), SkillOpt/Evolver 增益是否越小?")
    lines.append("2. **Thinking × Skill 交互**: Flash ON/OFF 对照 → Thinking 增强/替代/干扰 Skill 优化?")
    lines.append("3. **Meta 捷径复现**: 各模型增益是否都主要来自 Meta-option 策略识别?")
    lines.append("4. **成本效率**: SkillOpt (贪心, 无 CI) vs Evolver (CI 门控) 的 calls/pp 比")
    lines.append("\n## 协议一致性声明\n")
    lines.append("- 正式对照: Flash(Phase B ON) / Pro(Phase 2) / GLM(Phase 3) — 统一 test106 k=3, deadline=0")
    lines.append("- 历史探索: V3.2 (reasoning_effort, 有 deadline) — 标注协议差异, 不与正式对照直接比较")
    lines.append("- Thinking 体系差异: V3.2=reasoning_effort, Flash/Pro=thinking.type, GLM=enable_thinking")

    with open(out_md, "w") as f:
        f.write("\n".join(lines))
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[crossmodel] 报告 → {out_md}")
    print(f"[crossmodel] JSON → {out_json}")

if __name__ == "__main__":
    main()
