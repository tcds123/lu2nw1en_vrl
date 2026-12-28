#!/usr/bin/env python3
"""
Evolver-AR 阶段 B+C: 自主诊断 + 自主修订
从 Evolver 真实父本 (a650639fd7) 出发, 仅用 Train18 执行经验做诊断, 生成自主修订候选.

数据隔离红线:
  - 诊断/修订 prompt 只含 Train18 题面 + 父本 skill
  - 不含 Val53/Test106 题目/答案/错误轨迹
  - 不含 SkillOpt/R 技能文本
  - 不含 R 的新增策略 / 人工指定的正确选项规律
  - 不告诉模型哪些题是 Meta

复用:
  - tf_global_v2_math.run_one (评测单题, 含 reasoning 捕获)
  - tf_global_v2_math.load_split (加载 train18)
  - skill_evolver_math_f.llm (调 Flash 生成诊断/修订)
  - skill_evolver_math_f.clean_skill (清洗 LLM 输出)
"""
import sys, os, json, hashlib, time, datetime, traceback
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")
os.environ["TF_CAPTURE_REASONING"] = "1"
os.environ["TF_RUN_ONE_MAX_TOKENS"] = "32768"
os.environ["TF_RUN_ONE_TIMEOUT"] = "1800"

from tf_global_v2_math import run_one, load_split, set_temp, EVAL_TEMP
import skill_evolver_math_f as ev

# ── 路径 ──
PROJ = "/data/zhuldz/lunwen"
PARENT_SKILL = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
OUT_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"
os.makedirs(OUT_DIR, exist_ok=True)

def sha256_file(p):
    return hashlib.sha256(open(p,'rb').read()).hexdigest()[:8]

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ─────────────────────────────────────────────────────────
# 阶段 B: 在 Train18 上跑父本 skill, 收集成功/失败/截断轨迹
# ─────────────────────────────────────────────────────────
def collect_train18_trajectories(parent_skill, k=3):
    """在 train18 上跑父本 skill, 收集每题的完整轨迹."""
    set_temp(EVAL_TEMP)
    train_items = load_split(SPLIT, "train", shuffle_seed=0)
    print(f"[{now()}] train18: {len(train_items)} items, k={k}", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = {}
    with ThreadPoolExecutor(max_workers=15) as ex:
        futs = {ex.submit(run_one, it, parent_skill, "ar_diag", k): it for it in train_items}
        done = 0
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"id": str(it["id"]), "pass_rate": -3.0, "agent_ok": False, "fail_reason": repr(e)}
            results[str(it["id"])] = (it, r)
            done += 1
            print(f"[{now()}] train18 {done}/{len(train_items)} id={it['id']} pass={r.get('pass_rate',-3)} trunc={r.get('truncated',False)}", flush=True)

    # 分类: 失败 / 成功 / 截断
    failures, successes, truncations = [], [], []
    total_tokens = 0
    for qid, (it, r) in results.items():
        if not r.get("agent_ok"):
            continue
        ct = r.get("n_completion_tokens", 0)
        total_tokens += ct
        is_trunc = r.get("truncated", False) or r.get("finish_reason") == "length"
        # response + reasoning 摘录
        resp = str(r.get("response", ""))
        reasoning = str(r.get("reasoning", ""))
        rchars = r.get("n_reason_chars", len(reasoning))
        finish = r.get("finish_reason") or r.get("last_finish")
        # 摘录: response 头 400 + 若截断则 reasoning 头尾各 250
        resp_exc = resp[:400] if resp else ""
        if not resp_exc.strip() and reasoning:
            resp_exc = (f"[TRUNCATED reasoning {rchars}c finish={finish} content empty]\n"
                        f"HEAD: {reasoning[:250]}\n...TAIL: {reasoning[-250:]}")
        entry = {
            "id": qid,
            "theorem_type": it.get("theorem_type", "?"),
            "theorem": str(it.get("theorem") or "(n/a)")[:400],
            "question": str(it["question"])[:500],
            "choices": ev._format_choices(it["choices"])[:500],
            "pred": r.get("predicted_label", ""),
            "correct": r.get("correct_label", ""),
            "pass_rate": r.get("pass_rate", 0),
            "n_pass": r.get("n_pass", 0),
            "finish_reason": finish,
            "truncated": is_trunc,
            "n_completion_tokens": ct,
            "n_reason_chars": rchars,
            "response_excerpt": resp_exc,
        }
        if r["pass_rate"] == 0:
            failures.append(entry)
        else:
            successes.append(entry)
        if is_trunc:
            truncations.append(entry)

    print(f"[{now()}] train18 结果: failures={len(failures)} successes={len(successes)} truncations={len(truncations)} total_ct={total_tokens}", flush=True)
    return {
        "failures": failures, "successes": successes, "truncations": truncations,
        "n_items": len(train_items), "total_tokens": total_tokens, "raw_results": results,
    }

# ─────────────────────────────────────────────────────────
# 阶段 B: 自主诊断 prompt
# ─────────────────────────────────────────────────────────
DIAG_SYSTEM = (
    "You are an expert at analyzing the behavior of a mathematical-reasoning LLM that solves "
    "theorem-level multiple-choice questions (LiveMathematicianBench). You are given the current "
    "system-prompt (skill) the model uses, plus a set of the model's ACTUAL execution traces on a "
    "small training set — both its successes and its failures, including cases where reasoning was "
    "truncated. Your task is to AUTONOMOUSLY diagnose what is going wrong and what is going right. "
    "Do NOT assume any particular failure type; let the evidence guide you."
)

def build_diag_user(parent_skill, traj):
    parts = []
    parts.append("## CURRENT SKILL (the system prompt being diagnosed)\n")
    parts.append(parent_skill.strip())
    parts.append("\n\n## EXECUTION TRACES ON THE TRAINING SET (18 problems, k=3 sampling each)\n")
    parts.append(f"Total problems: {traj['n_items']}  Failures (all 3 samples wrong): {len(traj['failures'])}  "
                 f"Successes (at least 1 sample correct): {len(traj['successes'])}  "
                 f"Truncated (hit token limit): {len(traj['truncations'])}\n")

    # 失败轨迹 (全部, 优先展示)
    if traj["failures"]:
        parts.append("\n### FAILED problems (model got wrong across all samples)\n")
        for i, f in enumerate(traj["failures"], 1):
            parts.append(f"\n#### Failure {i} — id={f['id']} (type={f['theorem_type']})\n")
            parts.append(f"Theorem: {f['theorem']}\n")
            parts.append(f"Question: {f['question']}\n")
            parts.append(f"Choices:\n{f['choices']}\n")
            parts.append(f"Model predicted: {f['pred']!r} | Correct: {f['correct']!r}\n")
            parts.append(f"Truncated: {f['truncated']} | finish_reason: {f['finish_reason']} | "
                         f"reason_chars: {f['n_reason_chars']} | completion_tokens: {f['n_completion_tokens']}\n")
            parts.append(f"Model output excerpt:\n{f['response_excerpt']}\n")

    # 成功轨迹 (作对照)
    if traj["successes"]:
        parts.append("\n### SUCCESSFUL problems (model got at least one sample correct) — use as POSITIVE CONTRAST\n")
        for i, s in enumerate(traj["successes"], 1):
            parts.append(f"\n#### Success {i} — id={s['id']} (type={s['theorem_type']}, pass_rate={s['pass_rate']:.2f})\n")
            parts.append(f"Theorem: {s['theorem']}\n")
            parts.append(f"Question: {s['question']}\n")
            parts.append(f"Choices:\n{s['choices']}\n")
            parts.append(f"Model predicted: {s['pred']!r} | Correct: {s['correct']!r}\n")
            parts.append(f"Truncated: {s['truncated']} | finish_reason: {s['finish_reason']} | "
                         f"reason_chars: {s['n_reason_chars']} | completion_tokens: {s['n_completion_tokens']}\n")
            parts.append(f"Model output excerpt:\n{s['response_excerpt']}\n")

    # 截断轨迹汇总 (若与失败/成功重叠, 这里单独标出)
    if traj["truncations"]:
        trunc_ids = [t["id"] for t in traj["truncations"]]
        parts.append(f"\n### TRUNCATION SUMMARY\nProblems where reasoning hit the token limit (finish_reason=length): {trunc_ids}\n")
        parts.append("Note whether truncation correlates with failures or with correct-but-verbose reasoning.\n")

    parts.append("""
## YOUR DIAGNOSIS TASK

Autonomously analyze the above evidence. Organize your diagnosis under these headings:

1. **Undiscovered effective knowledge**: What useful task knowledge is the current skill MISSING that, if present, would plausibly help on the failures?

2. **Applicability conditions of existing knowledge**: The skill already contains some heuristics. On the failures, were those heuristics present but NOT triggered, or triggered but MISAPPLIED? Where exactly did the applicable condition fail?

3. **Knowledge conflicts**: Are there cases where two parts of the skill push toward different answers, or where a heuristic fires in the wrong context?

4. **Strategy-execution failures**: Where the skill's strategy was correct in principle, why did the model still fail to execute it (e.g. lost track of a quantifier, jumped to an answer too early, mis-ranked option strength)?

5. **Reasoning / decision / answer-output problems**: Problems in the reasoning chain itself, in the decision between options, or in outputting the final single label. Pay attention to truncation cases — does the model run out of budget before deciding?

6. **Effective decision procedures from successes**: From the successful traces, what concrete, transferable decision procedure did the model actually execute that the skill should make more explicit?

Be concrete and anchor every claim to specific problem ids. Do NOT invent problems you did not see. Do NOT assume any particular fix — your job here is diagnosis only, not rewriting.""")
    return "\n".join(parts)

# ─────────────────────────────────────────────────────────
# 阶段 C: 自主修订 prompt (不限制编辑形式)
# ─────────────────────────────────────────────────────────
REVISE_SYSTEM = (
    "You are an expert System-Prompt Engineer for a mathematical-reasoning LLM solving theorem-level "
    "multiple-choice questions (LiveMathematicianBench). You will revise an existing skill based on a "
    "diagnosis of the model's execution traces on a training set. You may edit the skill FREELY — "
    "local edits, adding/removing knowledge, merging rules, reordering priorities, restructuring "
    "sections, expanding knowledge, or rewriting entirely. Choose whatever edit form best addresses "
    "the diagnosis. There is NO requirement to preserve the original structure, and NO requirement to "
    "only append bullets."
)

def build_revise_user(parent_skill, diagnosis):
    return f"""## CURRENT SKILL (the system prompt to revise)

{parent_skill.strip()}

## DIAGNOSIS of the model's execution on the training set

{diagnosis.strip()}

## YOUR REVISION TASK

Produce a COMPLETE, revised system prompt (skill) that addresses the diagnosis. Rules:

1. You may edit FREELY: local modification, add/remove knowledge, merge rules, reorder execution priorities, restructure sections, expand knowledge, or fully rewrite. Choose the edit form that best fits the diagnosis — do not feel forced to only append bullets or to preserve the original section structure.
2. Every change must be anchored to a concrete finding in the diagnosis. Do not add generic advice ("be careful", "think step by step") — add CONCRETE, OPERATIONAL decision procedures the model can actually run.
3. Do NOT reference specific problem answers, option labels, or specific problem constants from the training set. The skill must generalize.
4. Do NOT encode any rule that says "the correct answer is usually option X" or any label-frequency pattern.
5. Keep the skill focused and operational — prefer fewer, sharper rules over many vague ones. There is no hard length limit, but avoid bloat.
6. The skill must end with a clear instruction to output the final answer as the single option label only.

## OUTPUT FORMAT

Output the full revised skill as a markdown document, starting with a single `#` title line. Do not wrap it in code fences. Do not include any commentary outside the skill text."""

# ─────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    log = {"start": now(), "stages": []}

    print(f"[{now()}] === Evolver-AR 阶段B+C ===", flush=True)
    parent_skill = open(PARENT_SKILL).read()
    parent_hash = sha256_file(PARENT_SKILL)
    print(f"[{now()}] parent: {PARENT_SKILL} hash={parent_hash} len={len(parent_skill)}B", flush=True)
    log["parent"] = {"path": PARENT_SKILL, "hash_sha256_8": parent_hash, "chars": len(parent_skill)}

    # ── 阶段 B-1: 收集 train18 轨迹 ──
    print(f"[{now()}] --- 阶段B-1: train18 轨迹收集 ---", flush=True)
    t_b1 = time.time()
    traj = collect_train18_trajectories(parent_skill, k=3)
    # 保存轨迹
    traj_path = f"{OUT_DIR}/train18_trajectories.json"
    # 保存不含 raw_results 的精简版 (raw_results 太大)
    traj_save = {k: v for k, v in traj.items() if k != "raw_results"}
    json.dump(traj_save, open(traj_path, "w"), ensure_ascii=False, indent=2)
    print(f"[{now()}] 轨迹已存: {traj_path}", flush=True)
    log["stage_B1"] = {"wall_s": round(time.time()-t_b1, 1), "n_items": traj["n_items"],
                       "n_fail": len(traj["failures"]), "n_succ": len(traj["successes"]),
                       "n_trunc": len(traj["truncations"]), "total_tokens": traj["total_tokens"],
                       "traj_path": traj_path}

    # ── 阶段 B-2: 自主诊断 ──
    print(f"[{now()}] --- 阶段B-2: 自主诊断 ---", flush=True)
    t_b2 = time.time()
    diag_user = build_diag_user(parent_skill, traj)
    diag_input_path = f"{OUT_DIR}/diagnosis_input.txt"
    open(diag_input_path, "w").write(f"# SYSTEM\n{DIAG_SYSTEM}\n\n# USER\n{diag_user}")
    print(f"[{now()}] 诊断输入已存: {diag_input_path} (user len={len(diag_user)})", flush=True)

    ev.set_temp(getattr(ev, "GEN_TEMP", 0.7))  # 生成端用 GEN_TEMP
    diagnosis = ev.llm(system=DIAG_SYSTEM, user=diag_user, max_tokens=32768, stage="ar_diagnosis")
    diag_path = f"{OUT_DIR}/diagnosis_output.txt"
    open(diag_path, "w").write(diagnosis)
    print(f"[{now()}] 诊断输出已存: {diag_path} (len={len(diagnosis)})", flush=True)
    log["stage_B2"] = {"wall_s": round(time.time()-t_b2, 1), "diag_input_path": diag_input_path,
                       "diag_output_path": diag_path, "diag_chars": len(diagnosis)}

    # ── 阶段 C: 自主修订 ──
    print(f"[{now()}] --- 阶段C: 自主修订 (AR1) ---", flush=True)
    t_c = time.time()
    revise_user = build_revise_user(parent_skill, diagnosis)
    revise_input_path = f"{OUT_DIR}/revise_AR1_input.txt"
    open(revise_input_path, "w").write(f"# SYSTEM\n{REVISE_SYSTEM}\n\n# USER\n{revise_user}")
    print(f"[{now()}] 修订输入已存: {revise_input_path} (user len={len(revise_user)})", flush=True)

    ar1_raw = ev.llm(system=REVISE_SYSTEM, user=revise_user, max_tokens=32768, stage="ar_revise")
    ar1 = ev.clean_skill(ar1_raw, fallback=parent_skill)
    ar1_path = f"{OUT_DIR}/candidate_AR1.md"
    open(ar1_path, "w").write(ar1)
    ar1_hash = hashlib.sha256(ar1.encode()).hexdigest()[:8]
    print(f"[{now()}] AR1 候选已存: {ar1_path} hash={ar1_hash} len={len(ar1)}B", flush=True)

    # diff (简单行级)
    import difflib
    diff = list(difflib.unified_diff(parent_skill.splitlines(keepends=True),
                                     ar1.splitlines(keepends=True),
                                     fromfile=f"parent_{parent_hash}", tofile=f"AR1_{ar1_hash}", n=1))
    diff_path = f"{OUT_DIR}/diff_AR1_vs_parent.txt"
    open(diff_path, "w").write("".join(diff))
    print(f"[{now()}] diff 已存: {diff_path} (lines={len(diff)})", flush=True)
    log["stage_C"] = {"wall_s": round(time.time()-t_c, 1), "ar1_path": ar1_path,
                      "ar1_hash_sha256_8": ar1_hash, "ar1_chars": len(ar1),
                      "ar1_diff_lines": len(diff), "diff_path": diff_path,
                      "revise_input_path": revise_input_path}

    log["end"] = now()
    log["total_wall_s"] = round(time.time()-t0, 1)
    log_path = f"{OUT_DIR}/diagnose_revise_log.json"
    json.dump(log, open(log_path, "w"), ensure_ascii=False, indent=2)
    print(f"[{now()}] === 阶段B+C完成 === total={log['total_wall_s']}s log={log_path}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
