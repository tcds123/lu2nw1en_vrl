"""B1: verify the problem contracts of the 21 selection questions.

Read-only on existing artifacts. Writes a JSON summary to stdout.
For each of the 21 questions in historical_val_excluded_ids (the subset of the
99-question selection set used by GLM/Pro SkillOpt training), recover:
  - raw APPS-Plus record (data_with_id.json): prompt, canonical_solution, starter_code, inputs/outputs
  - Bolton-split val item: question, raw test_code, raw_solution
  - truncated runtime test_code (truncate_test_code, as load_split does)
  - question used in the selection_eval records (must equal split item question)
  - independent contract: entry kind/name/params, arg binding, return type, comparison rule, ambiguity flags
  - pairing order: raw vs truncated (truncation sorts pairs by size -> order changes)

We deliberately do NOT look at any candidate scores here.
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
sys.path.insert(0, str(ROOT / "data/OpenCodeInstruct"))
from json2parquet_skillopt import truncate_test_code  # noqa: E402


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def first_sig(question):
    """First `def` in the question text with its class context (if any)."""
    lines = question.splitlines()
    in_class = None
    for idx, line in enumerate(lines):
        m = re.match(r"^class\s+(\w+)\b", line)
        if m:
            in_class = m.group(1)
        m = re.match(r"^(\s*)def\s+(\w+)\s*\(([^)]*)\)\s*(?:->\s*([^:]+))?:", line)
        if m:
            indent, name, params_raw, ret = m.groups()
            params = [p.strip().split(":")[0].split("=")[0].strip()
                      for p in params_raw.split(",") if p.strip()]
            is_self = bool(params) and params[0] == "self"
            kind = "class_method" if (indent or is_self) else "standalone_function"
            if indent and not is_self:
                kind = "indented_def_no_self"
            return {"line": idx + 1, "class": in_class if (indent or is_self) else None,
                    "name": name, "params": params, "ret": (ret or "").strip(), "kind": kind}
    return None


def sig_count(question):
    return len(re.findall(r"(?m)^\s*def\s+\w+\s*\(", question))


INLINE_MENTION = re.compile(r"(?:^|[\s(])[A-Za-z_]\w*\s*\(")


def independent_contract(item_raw, item_split):
    q = item_split["question"]
    sig = first_sig(q)
    tc_raw = json.loads(item_raw["test_code"]) if isinstance(item_raw.get("test_code"), str) else item_raw.get("test_code")
    inputs, outputs = item_raw["inputs"], item_raw["outputs"]
    first_in = inputs[0] if inputs else None
    first_out = outputs[0] if outputs else None
    shape = {
        "n_inputs": len(inputs), "n_outputs": len(outputs),
        "first_input_is_list": isinstance(first_in, list),
        "first_input_is_wrapped_args": bool(
            isinstance(first_in, list) and len(first_in) == 1 and isinstance(first_in[0], list)),
        "first_input_N": (first_in[0][0] if isinstance(first_in, list) and first_in
                          and isinstance(first_in[0], list) and first_in[0] else None),
        "first_output": json.dumps(first_out)[:80],
        "first_output_type": type(first_out).__name__,
        "all_inputs_are_arg_lists": all(isinstance(x, list) for x in inputs),
    }
    # Heuristic check: does the prompt mention stdin/standard input as an instruction?
    ql = q.lower()
    stdin_mentions = [m.group(0) for m in re.finditer(r"[^\n]*(?:stdin|standard input)[^\n]*", ql)]
    amb = []
    if sig is None:
        amb.append("no_def_signature_in_question")
    if "n" in shape and shape["first_input_N"] is not None:
        amb.append("N_field_equals_%d" % shape["first_input_N"])
    # A def signature can only be a function entry if the tests provide args.
    if sig is not None and not shape["all_inputs_are_arg_lists"]:
        amb.append("signature_but_not_all_inputs_lists")
    if sig is not None and sig["kind"] == "class_method" and len(sig["params"]) - 1 > 1:
        # multiple args: data may store args as a list or as a single list argument
        amb.append("multi_arg_method_binding_requires_check")
    if sig is not None and sig["kind"] == "class_method" and len(sig["params"]) - 1 == 1:
        p1 = shape["first_input_is_wrapped_args"] and isinstance(first_in[0][0], list) if first_in else False
        if not p1:
            amb.append("single_arg_method_but_first_input_not_wrapped_list")
    if sig is not None and sig["kind"] == "standalone_function":
        amb.append("standalone_function_signature")
    if sig is not None and len(inputs[0]) != max(1, len([p for p in sig["params"] if p != "self"])) \
            and not shape["first_input_is_wrapped_args"]:
        amb.append("argcount_mismatch_possible_list_arg")
    if stdin_mentions:
        amb.append("prompt_mentions_stdin_word")
    return {
        "entry_kind": sig["kind"] if sig else None,
        "entry_name": sig["name"] if sig else None,
        "class_name": sig["class"] if sig else None,
        "params": sig["params"] if sig else None,
        "ret": sig["ret"] if sig else None,
        "n_def_in_question": sig_count(q),
        "return_value_source": "first_output_element_of_outputs (N,False,arg) vs first_input_N",
        "return_type_inferred": ("bool" if isinstance(first_out[0] if isinstance(first_out, list) and first_out else None, bool)
                                 else type(first_out[0]).__name__ if isinstance(first_out, list) and first_out else type(first_out).__name__),
        "comparison_rule": "exact value equality; bool != int (D5) ; expected serialized [[value]] or [[false]] etc.",
        "shape": shape,
        "ambiguity_flags": amb,
    }


def main():
    man = json.loads((ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json").read_text())
    excluded = set(man["historical_val_excluded_ids"])
    glm_sel = json.loads((ROOT / "for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/selection_eval_baseline/results.json").read_text())
    sel21 = [x["id"] for x in glm_sel if x["id"] in excluded]
    raw = {str(x["id"]): x for x in json.loads((ROOT / "data/APPS_Plus/data/v1/data_with_id.json").read_text())}
    split_val = {str(x["id"]): x for x in json.loads((ROOT / "data/appsplus_seed42_boltonsplit/val/items.json").read_text())}
    arch_val = {str(x["id"]): x for x in json.loads((ROOT / "for_review/archive/20261202/data/appsplus_seed42/val/items.json").read_text())}
    sel_question = {x["id"]: x["question"] for x in glm_sel}

    rows = []
    for qid in sel21:
        r = raw[qid]
        s = split_val.get(qid)
        a = arch_val.get(qid)
        assert s is not None and a is not None, qid
        # identity checks by content, not by directory name
        assert s["question"] == sel_question[qid], f"{qid}: split question != selection question"
        assert a["question"] == s["question"], f"{qid}: archive question != split question"
        assert json.loads(a["test_code"]) == json.loads(s["test_code"]), f"{qid}: archive test_code != split test_code"
        raw_tc = json.dumps({"stdin": r["inputs"], "stdout": r["outputs"]}, ensure_ascii=False)
        rt_tc = truncate_test_code(s["test_code"])
        rt_obj = json.loads(rt_tc)
        raw_obj = json.loads(s["test_code"])
        order_changed = raw_obj != rt_obj
        normalized_changed = ([(str(a), str(b)) for a, b in zip(raw_obj.get("stdin", []), raw_obj.get("stdout", []))]
                              != [(str(a), str(b)) for a, b in zip(rt_obj.get("stdin", []), rt_obj.get("stdout", []))])
        same_multiset = (sorted(str(x) for x in raw_obj.get("stdin", [])) == sorted(str(x) for x in rt_obj.get("stdin", []))
                         and sorted(str(x) for x in raw_obj.get("stdout", [])) == sorted(str(x) for x in rt_obj.get("stdout", [])))
        raw_vs_source = json.loads(raw_tc) == raw_obj
        contract = independent_contract({**r}, s)
        rows.append({
            "id": qid,
            "question_sha256": sha256_text(s["question"]),
            "question_first_line": s["question"].splitlines()[0][:120],
            "raw_prompt_len": len(r["prompt"]),
            "split_question_len": len(s["question"]),
            "split_question_equals_prompt_plus_starter": s["question"] == (r["prompt"].strip() + "\n\n" + (r["starter_code"] or "").strip()) if (r.get("starter_code") or "").strip() else None,
            "starter_code": r.get("starter_code"),
            "canonical_solution_md5": hashlib.md5(r["canonical_solution"].strip().encode()).hexdigest()[:10],
            "raw_solution_md5": hashlib.md5((s.get("raw_solution") or "").strip().encode()).hexdigest()[:10],
            "canonical_equals_raw_solution": (r["canonical_solution"].strip() == (s.get("raw_solution") or "").strip()),
            "raw_test_code_equals_data_with_id": raw_vs_source,
            "n_pairs_raw": len(raw_obj.get("stdin", [])),
            "n_pairs_runtime": len(rt_obj.get("stdin", [])),
            "truncate_changed_order_or_pairs": order_changed,
            "truncate_changed_str_pair_order": normalized_changed,
            "truncate_same_multiset": same_multiset,
            "raw_first_pair": [raw_obj["stdin"][0], raw_obj["stdout"][0]] if raw_obj.get("stdin") else None,
            "runtime_first_pair": [rt_obj["stdin"][0], rt_obj["stdout"][0]] if rt_obj.get("stdin") else None,
            "runtime_test_code_sha256": sha256_text(rt_tc),
            "test_code_sha256": sha256_text(s["test_code"]),
            "contract": contract,
        })
    kinds = {}
    for x in rows:
        k = x["contract"]["entry_kind"]
        kinds[k] = kinds.get(k, 0) + 1
    out = {
        "n_selection_questions": 99, "n_special": len(rows),
        "excluded_ids_in_selection": sorted(sel21, key=int),
        "entry_kind_counts": kinds,
        "order_changed_count": sum(x["truncate_changed_order_or_pairs"] for x in rows),
        "n_pairs_raw_total": sum(x["n_pairs_raw"] for x in rows),
        "n_pairs_runtime_total": sum(x["n_pairs_runtime"] for x in rows),
        "rows": rows,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
