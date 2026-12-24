#!/usr/bin/env python3
"""Flash Thinking study — Phase B 轮2: infra_fail 题补测 (2026-12-21).

用户硬性要求: infra_fail 应优先补测, 避免排除困难题引入选择偏差.
本脚本扫描 Phase B 轮1 产物, 对每个仍有 infra_fail 题的配置, 用 --items 白名单重跑这些题.

补测策略:
  - 同 arm / 同 budget / 同 skill / 同 k (口径完全一致)
  - --append 模式: 补测结果追加到原 jsonl (同 id 覆盖旧行)
  - 补测后仍 infra_fail 的题: 保留记录, 报告实际配对样本数

用法: python scripts/flash_study/infra_fail_retest.py --base outputs/.../unified_eval
"""
from __future__ import annotations
import argparse, json, os, sys, subprocess
from collections import defaultdict

ROOT = "/data/zhuldz/lunwen"


def scan_infra_fail(base):
    """扫描 base 目录, 返回 {config_key: [infra_fail_ids]}."""
    result = {}
    for fname in sorted(os.listdir(base)):
        if not fname.endswith(".jsonl") or ".summary" in fname or ".samples" in fname:
            continue
        path = os.path.join(base, fname)
        infra_ids = []
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("infra_fail"):
                infra_ids.append(str(d["id"]))
        if infra_ids:
            # 从文件名解析 arm + budget: e.g. S0_32768.jsonl
            stem = fname.replace(".jsonl", "")
            parts = stem.rsplit("_", 1)
            if len(parts) == 2:
                arm, budget = parts
                result[(arm, int(budget))] = infra_ids
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="unified_eval 目录")
    a = ap.parse_args()

    print(f"[infra-retest] 扫描 {a.base} 中的 infra_fail 题...")
    infra_map = scan_infra_fail(a.base)

    if not infra_map:
        print("[infra-retest] ✅ 无 infra_fail 题, 无需补测")
        return

    total = sum(len(v) for v in infra_map.values())
    print(f"[infra-retest] 发现 {len(infra_map)} 个配置共 {total} 题 infra_fail:")
    for (arm, budget), ids in sorted(infra_map.items()):
        print(f"  {arm} @{budget}: {len(ids)} 题 → {ids[:8]}{'...' if len(ids)>8 else ''}")

    # 逐配置补测
    for (arm, budget), ids in sorted(infra_map.items()):
        items_arg = ",".join(ids)
        out = os.path.join(a.base, f"{arm}_{budget}.jsonl")
        # skill 路径从 summary.json 读
        summ_path = out + ".summary.json"
        skill_path = None
        if os.path.exists(summ_path):
            skill_path = json.load(open(summ_path)).get("skill_path")
        if not skill_path or not os.path.exists(skill_path):
            print(f"[infra-retest] ⚠ {arm} @{budget}: 找不到 skill 路径, 跳过补测")
            continue

        trace_dir = os.path.join(a.base, f"trace_{arm}_{budget}_retest")
        print(f"\n[infra-retest] 补测 {arm} @{budget}: {len(ids)} 题, skill={skill_path}")
        cmd = [
            sys.executable, "-u", f"{ROOT}/scripts/flash_study/unified_eval_3arm.py",
            "--arm", arm, "--skill", skill_path,
            "--budget", str(budget), "--k", "3",
            "--out", out, "--trace-dir", trace_dir,
            "--workers", "15", "--items", items_arg,
        ]
        print(f"[infra-retest] cmd: {' '.join(cmd[:6])} ... --items {len(ids)}ids")
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"[infra-retest] {arm} @{budget} 补测完成 (rc={r.returncode})")

    # 补测后重新扫描残留
    print(f"\n[infra-retest] 补测后重新扫描残留 infra_fail...")
    residual = scan_infra_fail(a.base)
    res_total = sum(len(v) for v in residual.values())
    if res_total == 0:
        print(f"[infra-retest] ✅ 全部 infra_fail 题补测成功, 无残留")
    else:
        print(f"[infra-retest] ⚠ 仍有 {res_total} 题 infra_fail 残留 (可能 API 持续故障):")
        for (arm, budget), ids in sorted(residual.items()):
            print(f"  {arm} @{budget}: {len(ids)} 题 → {ids[:5]}")
    print(f"[infra-retest] 报告须披露: 实际配对样本数 = 106 - 残留 infra_fail (排除困难题会引入选择偏差)")


if __name__ == "__main__":
    main()
