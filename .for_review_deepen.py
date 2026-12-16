#!/usr/bin/env python3
"""for_review 深度完善: 复制 APPS-Plus/AIME/SkillOpt 源码 + 恢复 Flash 结果 + AIME heldout.
复制时脱敏 msk-key, 不改源文件."""
import re, shutil, json, hashlib
from pathlib import Path

ROOT = Path("/data/zhuldz/lunwen")
DST = ROOT / "for_review"
KEY_RE = re.compile(r"msk-[0-9a-f]{16,}")

def cp_redact(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = src.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        shutil.copy2(src, dst); return f"[BIN] {src.name}"
    new = KEY_RE.sub("msk-REDACTED-FOR-REVIEW", text)
    dst.write_text(new, encoding="utf-8")
    return f"[OK] {src} -> {dst}"

def cp_raw(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst); return f"[RAW] {src.name}"

def cp_tree(src_dir, dst_dir, suffixes=None, max_size_mb=5):
    """递归复制, 跳过大文件."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    n = 0; skipped = 0
    for p in src_dir.rglob("*"):
        if p.is_dir(): continue
        if suffixes and p.suffix not in suffixes: continue
        if p.stat().st_size > max_size_mb * 1024 * 1024:
            skipped += 1; continue
        rel = p.relative_to(src_dir)
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            text = p.read_text(encoding="utf-8")
            new = KEY_RE.sub("msk-REDACTED-FOR-REVIEW", text)
            dst.write_text(new, encoding="utf-8")
        except UnicodeDecodeError:
            shutil.copy2(p, dst)
        n += 1
    return n, skipped

R = []
print("=== 1. APPS-Plus 线源码 ===")
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py",
                   DST/"code/appsplus/tf_skill_optimizer_appsplus.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/appsplus_eval_v2.py",
                   DST/"code/appsplus/appsplus_eval_v2.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/appsplus_eval_runner.py",
                   DST/"code/appsplus/appsplus_eval_runner.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/appsplus_contract_oracle.py",
                   DST/"code/appsplus/appsplus_contract_oracle.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/validate_routing_appsplus.py",
                   DST/"code/appsplus/validate_routing_appsplus.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/eval_skillopt_baseline.py",
                   DST/"code/appsplus/eval_skillopt_baseline.py"))
# custom_reward (核心奖励/门控/Net/Soft/Routed)
R.append(cp_redact(ROOT/"rl/train/verl1/custom_reward.py",
                   DST/"code/appsplus/custom_reward.py"))

print("=== 2. AIME 线源码 ===")
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/skill_evolver_aime_v2.py",
                   DST/"code/aime/skill_evolver_aime_v2.py"))
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/tf_global_v2_aime.py",
                   DST/"code/aime/tf_global_v2_aime.py"))

print("=== 3. 数学线 Original Evolver (非E, APPS-Plus/Pro 历史) ===")
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/skill_evolver_math.py",
                   DST/"code/math/skill_evolver_math_original.py"))
# E 版 (含 Prune/Merge)
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/skill_evolver_math_e.py",
                   DST/"code/math/skill_evolver_math_e.py"))
# SkillOpt math
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/tf_skill_optimizer_math.py",
                   DST/"code/math/tf_skill_optimizer_math.py"))
# tf_skill_optimizer (旧/appsplus)
R.append(cp_redact(ROOT/"rl/train/verl1/skill_evolution/tf_skill_optimizer.py",
                   DST/"code/appsplus/tf_skill_optimizer_legacy.py"))

print("=== 4. SkillOpt 核心实现 (baselines/skillopt) ===")
n, sk = cp_tree(ROOT/"baselines/skillopt/skillopt", DST/"code/skillopt_core",
                suffixes={".py"})
R.append(f"[TREE] skillopt_core -> {n} .py (skip {sk} large)")

print("=== 5. 经验提取/合并/模板 ===")
for f in ["extractor.py","extractor_math.py","cache.py","score_skills.py","scorer.py",
          "enhance_skills.py","updater.py","injector.py","inject_experiences.py",
          "skill_loop.py","templates.py","templates_math.py","templates_aime.py",
          "templates_math_v3.py","ablation_test.py"]:
    src = ROOT/"experience"/f
    if src.exists():
        R.append(cp_redact(src, DST/"code/experience"/f))

print("=== 6. 模型后端 / Thinking 适配脚本 ===")
for f in ["flash_thinking_patch.py","glm_thinking_off_patch.py","mock_stream_patch.py",
          "qwen_stream_patch.py","diag_glm_thinking_on.py","diag_thinking_field_matrix.py",
          "diag_v32_thinking_http.py"]:
    src = ROOT/"scripts"/f
    if src.exists():
        R.append(cp_redact(src, DST/"code/model_backend"/f))
# v3 thinking 统一 launcher/common
for f in ["v3_thinking_common.py","v3_thinking_launch.py","v3_thinking_commit.py",
          "v3_rpd_coordinator.py","thinking_s0_gate.py","verify_thinking_evidence.py",
          "run_replay_eval.py"]:
    src = ROOT/"scripts"/f
    if src.exists():
        R.append(cp_redact(src, DST/"code/thinking_3arm"/f))

print("=== 7. 恢复 Flash 历史正向结果 (从 archive) ===")
ARC = DST/"archive/20261202/outputs"
# Flash Evolver (Arm1, +2.68pp p=8e-4) — 唯一文件
R.append(cp_raw(ARC/"appsplus_evolver_flash/tf_run_log.json",
                DST/"results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json"))
# Flash SkillOpt baseline
for f in (ARC/"appsplus_skillopt_flash").iterdir():
    if f.is_file():
        R.append(cp_raw(f, DST/"results/crossmodel_appsplus/flash/appsplus_skillopt_flash"/f.name))
# Flash static S0 2765
for f in (ARC/"appsplus_static_s0_2765").iterdir():
    if f.is_file():
        R.append(cp_raw(f, DST/"results/crossmodel_appsplus/flash/appsplus_static_s0_2765"/f.name))
# Flash baseline audit
for f in (ARC/"flash_baseline").iterdir():
    if f.is_file():
        R.append(cp_raw(f, DST/"results/crossmodel_appsplus/flash/flash_baseline"/f.name))

print("=== 8. APPS-Plus SkillOpt 结果 (Pro + GLM) ===")
for d, tag in [("skillopt_appsplus_deepseek-v4-pro_20261203_140259","pro"),
               ("skillopt_appsplus_glm-5.2_20261206_202150","glm-5.2")]:
    src = ROOT/"outputs"/d
    n, sk = cp_tree(src, DST/"results/crossmodel_appsplus"/tag/"skillopt_train",
                    suffixes={".json",".md"})
    R.append(f"[TREE] {tag} skillopt_train -> {n} files")

print("=== 9. P2 机制桶 (A_resguard / mechbucket) ===")
for d in ["p2_mechbucket_arm_20261215_085901","p2_mechbucket_arm_20261214_184931",
          "p1b_recover_20261214"]:
    src = ROOT/"outputs/rq3"/d
    if src.exists():
        n, sk = cp_tree(src, DST/"results/crossmodel_appsplus/pro"/d,
                        suffixes={".json",".jsonl"})
        R.append(f"[TREE] {d} -> {n} files")

print("=== 10. Flash protocol 20261215 (新对照原始请求/响应) ===")
n, sk = cp_tree(ROOT/"outputs/flash_protocol_20261215",
                DST/"results/thinking_3arm/flash_protocol_20261215",
                suffixes={".json",".txt"})
R.append(f"[TREE] flash_protocol -> {n} files")

print("=== 11. AIME heldout 结果 ===")
for d in ["aime26_heldout","aime25_heldout","token_budget_ablation_aime"]:
    src = ROOT/"outputs"/d
    if src.exists() and any(src.rglob("*")):
        n, sk = cp_tree(src, DST/"results/aime"/d, suffixes={".json",".jsonl",".md"})
        R.append(f"[TREE] {d} -> {n} files (skip {sk})")
    else:
        R.append(f"[SKIP] {d} (empty/missing)")

for r in R: print(r)
print(f"\n总计 {len(R)} 项")
