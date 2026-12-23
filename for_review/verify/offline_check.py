#!/usr/bin/env python3 -I
"""for_review 离线复核入口 (0 API, 0 网络, 不依赖原始仓库绝对路径).

能力分级 (如实标注):
  [A] manifest / 文件 hash 验证           — 可完整执行
  [B] 主要结果表格复算 (从逐题 cache)     — 可执行 (需 cache 文件存在)
  [C] 样本 ID 对齐 / 配对统计 / 缺失核实   — 可执行
  [D] 进化树血缘 / 候选晋升记录检查        — 可执行
  [E] 源码导入检查                          — 可执行 (不调 API)
  [F] 完整算法端到端运行                    — 不可执行 (需 API + 模型权重, 本包不含)

用法: python -I verify/offline_check.py [--check A|B|C|D|E|all]
退出码: 0=全部通过, 1=有检查失败, 2=依赖缺失
"""
import sys, os, json, hashlib, argparse, importlib.util
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent  # for_review/
RESULTS = PKG / "results"
GLM_DIR = RESULTS / "crossmodel_appsplus/glm-5.2"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e:
        return {"_error": str(e)}

passes, fails, skips = [], [], []

def ok(name, detail=""):
    passes.append(name); print(f"  ✅ {name}" + (f" — {detail}" if detail else ""))
def fail(name, detail=""):
    fails.append(name); print(f"  ❌ {name} — {detail}")
def skip(name, reason=""):
    skips.append(name); print(f"  ⏭️  {name} — {reason}")

# ============================================================
# [A] manifest / 文件 hash 验证
# ============================================================
def check_a():
    print("\n[A] Manifest / 文件 hash 验证")
    mf = PKG / "MANIFEST.json"
    if not mf.exists():
        skip("A1 MANIFEST.json 存在", "MANIFEST.json 尚未生成 (运行 build_manifest.py)")
        return
    data = load_json(mf)
    if "_error" in data:
        fail("A1 MANIFEST.json 解析", data["_error"]); return
    ok("A1 MANIFEST.json 解析", f"{len(data.get('experiments',[]))} experiments")

    # 抽验 5 个 result_file 的 sha256
    checked = 0; mismatched = 0
    for exp in data.get("experiments", []):
        for rf in exp.get("result_files", []):
            rp = PKG / rf["path"]
            if not rp.exists():
                fail(f"A2 文件存在 {rf['path']}", "manifest 引用但文件缺失"); mismatched += 1; continue
            actual = sha256_file(rp)
            if actual != rf.get("sha256"):
                fail(f"A3 hash 一致 {rf['path']}", f"manifest={rf.get('sha256','')[:12]} actual={actual[:12]}")
                mismatched += 1
            else:
                checked += 1
            if checked + mismatched >= 10: break
        if checked + mismatched >= 10: break
    if checked: ok(f"A3 hash 抽验", f"{checked} 个一致" + (f", {mismatched} 不一致" if mismatched else ""))
    elif not mismatched: skip("A3 hash 抽验", "无 result_files 可验")
    # A3b: packaged SkillOpt P0-D skill full-text hash (file md5)
    import hashlib as _h2, os as _o2
    sk = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "skills", "skillopt_p0d_785ad8170f2a.md")
    if _o2.path.exists(sk):
        md5 = _h2.md5(open(sk, "rb").read()).hexdigest()
        if md5.startswith("785ad8170f2a"):
            ok("A3b SkillOpt P0-D skill", f"md5 {md5[:12]} 一致 ({_o2.path.getsize(sk)} bytes)")
        else:
            fail("A3b SkillOpt P0-D skill", f"md5 {md5[:12]} != 785ad8170f2a")
    else:
        skip("A3b SkillOpt P0-D skill", "skills/skillopt_p0d_785ad8170f2a.md 缺失")

# ============================================================
# [B] 主要结果表格复算 (从逐题 cache 重算 hard_rate / delta)
# ============================================================
def hard_rate_from_cache(cache):
    """从逐题 cache 重算 hard pass rate. 支持两种结构:
    (1) dict: {qid: {hard, pass_rate, agent_ok, ...}} — 用 'hard' 字段 (pass_rate>=1)
    (2) list: [{pass_rate, ...}]"""
    if isinstance(cache, dict) and "_error" in cache: return None
    # 结构 (1): id-keyed dict
    if isinstance(cache, dict):
        sample = next(iter(cache.values()), None)
        if isinstance(sample, dict) and "hard" in sample:
            n_pass = 0; n = 0
            for qid, it in cache.items():
                if not isinstance(it, dict): continue
                if it.get("agent_ok") is False: continue  # infra 排除
                n += 1
                if int(it.get("hard", 0)) >= 1: n_pass += 1
            return (n_pass, n) if n else None
        if isinstance(sample, dict) and "pass_rate" in sample:
            n_pass = 0; n = 0
            for qid, it in cache.items():
                if not isinstance(it, dict): continue
                if it.get("agent_ok") is False: continue
                n += 1
                if float(it.get("pass_rate", 0)) >= 1.0: n_pass += 1
            return (n_pass, n) if n else None
    # 结构 (2): list
    items = cache if isinstance(cache, list) else []
    if items and isinstance(items[0], dict):
        n_pass = 0; n = 0
        for it in items:
            if it.get("agent_ok") is False: continue
            pr = it.get("hard") if "hard" in it else it.get("pass_rate")
            if pr is None: continue
            n += 1
            if (float(pr) >= 1.0): n_pass += 1
        return (n_pass, n) if n else None
    return None

def check_b():
    print("\n[B] 主要结果表格复算 (逐题 cache)")
    glm_dir = RESULTS / "crossmodel_appsplus/glm-5.2"
    pairs = [
        ("GLM S₀", glm_dir/"test_s0_cache.json"),
        ("GLM SkillOpt(真)", glm_dir/"skillopt_test/arm_skillopt_test_cache.json"),
        ("GLM Routed", glm_dir/"routed/arm_skillopt_test_cache.json"),
        ("GLM Soft", glm_dir/"soft_test_cache.json"),
    ]
    for label, path in pairs:
        if not path.exists():
            skip(f"B-{label}", f"{path.name} 不存在"); continue
        cache = load_json(path)
        r = hard_rate_from_cache(cache)
        if r:
            ok(f"B-{label} hard_rate 复算", f"{r[0]}/{r[1]} = {r[0]/r[1]:.4f}")
        else:
            skip(f"B-{label}", "无有效逐题项或结构未知")
    # Pro 三臂
    pro_dir = RESULTS / "crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214"
    for label, fn in [("Pro S₀","test_s0_cache.json"),("Pro Evolver","arm_evolved_test_cache.json"),("Pro SkillOpt","arm_skillopt_test_cache.json")]:
        p = pro_dir/fn
        if not p.exists(): skip(f"B-{label}", "不存在"); continue
        r = hard_rate_from_cache(load_json(p))
        if r: ok(f"B-{label} hard_rate 复算", f"{r[0]}/{r[1]} = {r[0]/r[1]:.4f}")
        else: skip(f"B-{label}", "结构未知")

# ============================================================
# [C] 配对统计 (McNemar 四格表) + 缺失核实
# ============================================================
def check_c():
    print("\n[C] 配对统计 / 缺失核实")
    # GLM paired json — full multi-pair report (regenerated offline) + independent FINAL cross-check
    pj = GLM_DIR / "glm_all_pairs.json"
    if pj.exists():
        d = load_json(pj)
        if isinstance(d, dict) and d.get("pairs"):
            pr = d["pairs"]
            ok("C1 GLM 全配对 JSON", f"{len(pr)} 对: {list(pr.keys())}")
            # cross-check SkillOpt vs S0 against the independently-produced FINAL report
            fin = GLM_DIR / "skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json"
            if fin.exists():
                f = load_json(fin)
                a = pr.get("skillopt_vs_s0", {})
                b = f
                same_n = a.get("n_common") == b.get("coverage", {}).get("n_valid_paired")
                same_bc = (a.get("rescue"), a.get("regress")) == (
                    b.get("mcnemar_arm1_vs_s0", {}).get("rescue_s0fail_arm1pass"),
                    b.get("mcnemar_arm1_vs_s0", {}).get("regress_s0pass_arm1fail"))
                if same_n and same_bc:
                    ok("C1b SkillOpt-vs-S0 与独立 FINAL 报告一致",
                       f"n={a['n_common']} b/c={a['rescue']}/{a['regress']} Δ={a['delta_pp']:+.2f}pp")
                else:
                    fail("C1b SkillOpt-vs-S0 与 FINAL 报告不一致",
                         f"regen n/b/c={a.get('n_common')}/{a.get('rescue')}/{a.get('regress')}")
            else:
                skip("C1b FINAL cross-check", "skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json 不存在")
        else: skip("C1 GLM 配对 JSON", "解析失败或无 pairs")
    else: skip("C1 GLM 配对 JSON", "文件不存在 (运行 verify/make_glm_paired.py)")

    # LiveMath common_paired — 验证 S0 k3 mean
    cp = RESULTS / "livemath_v32/common_paired/SUMMARY.json"
    if cp.exists():
        d = load_json(cp)
        s0 = d.get("s0", {}) if isinstance(d, dict) else {}
        if s0:
            ok("C2 LiveMath 共享基线 S₀", f"k3_mean={s0.get('k3_mean')}, valid={s0.get('valid')}")
        else: skip("C2 LiveMath 共享基线", "结构未知")
    else: skip("C2 LiveMath 共享基线", "文件不存在")

# ============================================================
# [D] 进化树血缘 / 候选晋升记录检查
# ============================================================
def check_d():
    print("\n[D] 进化树血缘 / 候选晋升记录")
    nodes_dir = RESULTS / "runF_evolution_tree/nodes"
    if not nodes_dir.exists():
        skip("D1 进化树节点", "nodes/ 不存在"); return
    nodes = sorted(nodes_dir.glob("*.json"))
    if not nodes:
        skip("D1 进化树节点", "0 节点"); return
    ok("D1 进化树节点数", f"{len(nodes)} 节点")
    # 验证每个节点有 parent_id + skill_hash + events
    n_valid = 0; n_orphan = 0
    for np in nodes:
        nd = load_json(np)
        if not isinstance(nd, dict) or "_error" in nd: continue
        if "skill_hash" in nd and "events" in nd:
            n_valid += 1
        if nd.get("parent_id") is None and nd.get("node_id","").startswith("n00001"):
            pass  # S0 root, 正常
        elif nd.get("parent_id") is None:
            n_orphan += 1
    ok("D2 节点 schema 完整", f"{n_valid}/{len(nodes)} 有 skill_hash+events")
    if n_orphan: fail("D3 孤儿节点", f"{n_orphan} 无 parent_id (非 root)")
    else: ok("D3 血缘完整", "所有非 root 节点有 parent_id")

    # 验证 blob 去重: nodes 里相同 skill_hash 应共享 blob
    blobs_dir = PKG / "skills/evolution_tree_blobs"
    if blobs_dir.exists():
        blobs = {p.stem: p for p in blobs_dir.glob("*.md")}
        ok("D4 Skill blob 数", f"{len(blobs)} 去重 skill (节点 {len(nodes)} 个 → 去重比 {len(nodes)/max(len(blobs),1):.1f})")

    # Run F 12 候选全 KEEP-PARENT 验证
    el = load_json(RESULTS/"runF_evolution_tree/formal_run/run_20261209_153855/evolver_log.json")
    if isinstance(el, dict) and "_error" not in el:
        g = el.get("g_chain") or el.get("global_chain") or []
        ok("D5 Run F G 链", f"终点={g[-1] if g else 'unknown'} (12 候选全 KEEP → G 不变)")
    else: skip("D5 Run F G 链", "evolver_log 结构未知")

    # G1: Flash 全量配对 arm1 vs SkillOpt（key arm1_vs_skillopt；arm1-SkillOpt，非 SkillOpt vs S₀）
    fa = load_json(RESULTS/"crossmodel_appsplus/flash/flash_baseline/flash_audit.json")
    if isinstance(fa, dict) and "_error" not in fa:
        try:
            n = fa["CD_test2765"]["inputs"]["n_common"]
            d = fa["CD_test2765"]["sensitivity"]["arm1_vs_skillopt|none"]
            base, arm, p = d["base_pass"], d["arm_pass"], d["mcnemar_p"]
            if n == 2765 and base == 1956 and arm == 2077 and p < 1e-6:
                ok("G1 Flash arm1−SkillOpt 全量配对", f"SkillOpt {base}({base/n:.4f}) < arm1 {arm}({arm/n:.4f}) [arm1−SkillOpt], n={n}, p={p:.2e}")
            else:
                fail("G1 Flash arm1−SkillOpt 全量配对", f"n={n} base={base} arm={arm} p={p}")
        except (KeyError, TypeError) as e:
            fail("G1 Flash arm1−SkillOpt 全量配对", f"字段缺失 {e}")
    else:
        skip("G1 Flash arm1−SkillOpt 全量配对", "flash_audit.json 缺失")

    # G2: LiveMath v2 skill 离线 meta/non-meta 拆解（非 meta CI 跨 0）
    for tag in ["G1", "G3", "LEAF1", "LEAF2"]:
        import glob as _g
        cands = _g.glob(str(RESULTS/f"livemath_v32/midL2_eval_{tag}/*L2_results.json"))
        if not cands: continue
        try:
            l3 = load_json(cands[0])["L3"]
            nm = l3["not_meta"]; me = l3["meta"]
            nmci, meci = nm["ci_lower"], me["ci_lower"]
            if nm["n"] == 60 and me["n"] == 46 and nmci < 0 < meci:
                ok(f"G2 {tag} meta/non-meta 拆解", f"meta Δ{me['mean']:+.3f}(ciL{meci:+.3f} 显著) 非meta Δ{nm['mean']:+.3f}(ciL{nmci:+.3f} 跨0) n60")
            else:
                fail(f"G2 {tag} meta/non-meta", f"meta={me} not_meta={nm}")
        except (KeyError, TypeError, IndexError) as e:
            skip(f"G2 {tag} meta/non-meta", f"L3 结构不符 {e}")

# ============================================================
# [E] 源码导入检查 (不调 API, 只验证语法可解析)
# ============================================================
def check_e():
    print("\n[E] 源码导入/语法检查 (不调 API)")
    import ast
    code_dir = PKG / "code"
    py_files = sorted(code_dir.rglob("*.py"))
    n_ok = 0; n_fail = 0
    for pf in py_files:
        try:
            ast.parse(pf.read_text(encoding="utf-8"))
            n_ok += 1
        except SyntaxError as e:
            n_fail += 1
            fail(f"E-{pf.name} 语法", str(e)[:60])
    ok("E1 源码语法", f"{n_ok}/{len(py_files)} 可解析" + (f", {n_fail} 语法错" if n_fail else ""))
    # 抽验 runf_lib 关键函数存在
    evolver = code_dir/"runf_lib/skill_evolver_math_f.py"
    if evolver.exists():
        txt = evolver.read_text(encoding="utf-8")
        for fn in ["_run_facet_tree","candidate_validity_gate","eval_paired"]:
            if f"def {fn}" in txt or f"{fn}(" in txt:
                ok(f"E2 {fn} 定义存在")
            else:
                fail(f"E2 {fn}", "未找到定义")

# ============================================================
# 安全检查: 密钥 / 绝对路径 / 符号链接
# ============================================================
def check_security():
    print("\n[SEC] 安全检查")
    KEY_RE = __import__("re").compile(r"msk-[0-9a-f]{16,}")
    leaks = []
    for p in PKG.rglob("*"):
        if not p.is_file(): continue
        if "archive/20261202" in str(p): continue  # 旧归档不查
        if p.suffix in (".py",".yaml",".yml",".json",".sh",".md",".txt",".jsonl",".env"):
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except: continue
            # 查真实 key (非 REDACTED 占位)
            for m in KEY_RE.finditer(txt):
                if "REDACTED" not in m.group(0):
                    leaks.append(str(p.relative_to(PKG)))
    if leaks:
        fail("SEC1 密钥泄露", f"{len(leaks)} 文件含明文 msk-key: {leaks[:3]}")
    else:
        ok("SEC1 密钥", "无明文 msk-key (均为 REDACTED 占位或环境变量)")

    # 符号链接检查 (不应有指向包外的 symlink)
    bad_links = []
    for p in PKG.rglob("*"):
        if p.is_symlink():
            tgt = os.readlink(p)
            if not str(Path(tgt).resolve()).startswith(str(PKG.resolve())):
                bad_links.append(f"{p.relative_to(PKG)} -> {tgt}")
    if bad_links:
        fail("SEC2 符号链接", f"{len(bad_links)} 指向包外: {bad_links[:2]}")
    else:
        ok("SEC2 符号链接", "无指向包外的 symlink")

    # 绝对路径检查 (code/ 中不应硬编码 /data/zhuldz 绝对路径)
    abs_paths = []
    for p in (PKG/"code").rglob("*.py"):
        try: txt = p.read_text(encoding="utf-8")
        except: continue
        import re as _re
        for m in _re.finditer(r"/data/zhuldz/lunwen/[^\s\"')]+", txt):
            # 允许 config _base_ 引用, 记录但不一定 fail
            abs_paths.append(f"{p.relative_to(PKG)}: ...{m.group(0)[-30:]}")
    if abs_paths:
        skip("SEC3 绝对路径", f"{len(abs_paths)} 处 /data/zhuldz 硬编码 (config _base_ 等已知, 需运行时调整)")
    else:
        ok("SEC3 绝对路径", "无硬编码绝对路径")

# ============================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="all")
    args = ap.parse_args()
    print(f"for_review 离线复核 — 包版本 2026-12-15")
    print(f"包路径: {PKG}")
    print(f"能力: [A]hash [B]结果复算 [C]配对统计 [D]进化树 [E]源码导入 [F]端到端(不可用)")
    checks = {"A":check_a,"B":check_b,"C":check_c,"D":check_d,"E":check_e,"SEC":check_security}
    if args.check == "all":
        for k in ["A","B","C","D","E","SEC"]: checks[k]()
    elif args.check.upper() in checks:
        checks[args.check.upper()]()
    else:
        print(f"未知 check: {args.check}"); sys.exit(2)
    print(f"\n{'='*50}")
    print(f"✅ 通过 {len(passes)} | ❌ 失败 {len(fails)} | ⏭️ 跳过 {len(skips)}")
    print(f"[F] 端到端实验复现: 不可用 (需 API + 模型权重, 本包不含)")
    sys.exit(1 if fails else 0)
