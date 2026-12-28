#!/usr/bin/env python3
"""
周末研究报告生成 (任务书最终交付)
从 state.json + reports/ 生成 WEEKEND_REPORT.md
"""
import os, sys, json, datetime, csv

PROJ = "/data/zhuldz/lunwen"
W = f"{PROJ}/outputs/weekend_20261226/livemath"

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_csv(path):
    if not os.path.exists(path): return []
    with open(path) as f:
        return list(csv.DictReader(f))

def load_json(path):
    if not os.path.exists(path): return {}
    return json.load(open(path))

def main():
    state = load_json(f"{W}/state.json")
    manifest = load_json(f"{W}/manifest.json")
    main_t = load_csv(f"{W}/reports/main_table.csv")
    val_d = load_csv(f"{W}/reports/val_decisions.csv")
    paired = load_csv(f"{W}/reports/paired.csv")
    strata = load_csv(f"{W}/reports/strata.csv")
    ablation = load_csv(f"{W}/reports/ablation.csv")
    trunc = load_csv(f"{W}/reports/truncation.csv")
    budget = load_csv(f"{W}/reports/budget.csv")

    lines = [
        f"# LiveMathBench 周末实验报告 (Agent-B)",
        f"",
        f"生成: {now()}",
        f"T₀: {manifest.get('T0','?')}  截止: {manifest.get('deadline','?')}",
        f"",
        f"## 1. 执行摘要",
        f"",
    ]

    # 决策结果
    ar1 = state.get("tasks", {}).get("AR1_Val53", {})
    ar2 = state.get("tasks", {}).get("AR2", {})
    ar1_np = ar1.get("n_pass", "?")
    ar1_promoted = ar1.get("promoted", "?")
    parent_np = manifest.get("parent_val_n_pass", 75)

    lines.append(f"- 父本 (Evolver a650639fd7) Val53: {parent_np}/159 (mean=0.4717)")
    lines.append(f"- AR1 Val53: {ar1_np}/159, 晋升={ar1_promoted}")
    if ar2.get("status") not in ("pending", None, ""):
        ar2_np = ar2.get("n_pass", "?")
        lines.append(f"- AR2 Val53: {ar2_np}/159, 晋升={ar2.get('promoted','?')}")
    lines.append(f"- 晋升规则: n_pass > {parent_np} (strict integer /159)")
    lines.append("")

    lines.append("## 2. 主表 (main_table)")
    lines.append("")
    if main_t:
        lines.append("| 臂 | split | n_pass | mean_pass | 截断率 |")
        lines.append("|---|---|---|---|---|")
        for r in main_t:
            lines.append(f"| {r['arm']} | {r['split']} | {r['n_pass']} | {r['mean_pass']} | {r['truncation_rate']} |")
    else:
        lines.append("(无数据)")
    lines.append("")

    lines.append("## 3. Val53 决策 (val_decisions)")
    lines.append("")
    if val_d:
        lines.append("| 臂 | n_pass | 父本 | 晋升 | 决策 |")
        lines.append("|---|---|---|---|---|")
        for r in val_d:
            lines.append(f"| {r['arm']} | {r['n_pass']} | {r['parent_n_pass']} | {r['promoted']} | {r['decision']} |")
    lines.append("")

    lines.append("## 4. 配对比较 (paired)")
    lines.append("")
    if paired:
        lines.append("| 候选 | 父本 | split | n | delta_mean | CI_lower | CI_upper | 救回 | 回退 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in paired:
            lines.append(f"| {r['cand_arm']} | {r['parent_arm']} | {r['split']} | {r['n_paired']} | {r['delta_mean']} | {r['ci_lower']} | {r['ci_upper']} | {r.get('n_rescued','')} | {r.get('n_regressed','')} |")
    lines.append("")

    lines.append("## 5. 分层 (strata: Meta/Normal)")
    lines.append("")
    if strata:
        lines.append("| 臂 | split | 分层 | n | mean_pass | n_pass |")
        lines.append("|---|---|---|---|---|---|")
        for r in strata:
            lines.append(f"| {r['arm']} | {r['split']} | {r['stratum']} | {r['n']} | {r['mean_pass']} | {r['n_pass']} |")
    lines.append("")

    lines.append("## 6. 消融 (ablation: Append vs promoted)")
    lines.append("")
    if ablation:
        lines.append("| 类型 | 臂 | n_pass | mean_pass | vs_promoted |")
        lines.append("|---|---|---|---|---|")
        for r in ablation:
            lines.append(f"| {r['ablation_type']} | {r['arm']} | {r['n_pass']} | {r['mean_pass']} | {r.get('vs_promoted_delta','')} |")
    lines.append("")

    lines.append("## 7. 截断 (truncation)")
    lines.append("")
    if trunc:
        lines.append("| 臂 | split | n_samples | n_truncated | truncation_rate |")
        lines.append("|---|---|---|---|---|")
        for r in trunc:
            lines.append(f"| {r['arm']} | {r['split']} | {r['n_samples']} | {r['n_truncated']} | {r['truncation_rate']} |")
    lines.append("")

    lines.append("## 8. 预算 (budget)")
    lines.append("")
    if budget:
        lines.append("| 臂 | split | n_requests | total_tokens |")
        lines.append("|---|---|---|---|")
        for r in budget:
            lines.append(f"| {r['arm']} | {r['split']} | {r['n_api_requests']} | {r['total_completion_tokens']} |")
    lines.append("")

    lines.append("## 9. 任务状态")
    lines.append("")
    for task, info in state.get("tasks", {}).items():
        status = info.get("status", "?")
        detail = info.get("detail", info.get("progress", ""))
        lines.append(f"- **{task}**: {status} — {detail}")
    lines.append("")

    lines.append("## 10. 资产溯源")
    lines.append("")
    lines.append(f"详见 `reports/provenance.md`。父本 SHA: {manifest.get('parent_sha','?')}, AR1 SHA: {manifest.get('AR1_sha','?')}")
    lines.append("")
    lines.append("## 冻结资产")
    lines.append("")
    import glob
    for fz in sorted(glob.glob(f"{W}/freeze/*.json")):
        d = load_json(fz)
        lines.append(f"- {d.get('arm','?')}: sha={d.get('sha256_8','?')} val_n_pass={d.get('val_n_pass','?')}/159 promoted={d.get('promoted','?')}")
    lines.append("")

    with open(f"{W}/WEEKEND_REPORT.md", "w") as f:
        f.write("\n".join(lines))
    print(f"[{now()}] ✓ WEEKEND_REPORT.md 已生成: {W}/WEEKEND_REPORT.md", flush=True)

if __name__ == "__main__":
    main()
