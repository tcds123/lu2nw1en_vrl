#!/usr/bin/env python3
"""Export exact evaluator-only definitions for portable fixture replay, not runtime credentials or datasets."""
import argparse
import ast
from pathlib import Path
from replay import APPS, NATIVE, TRUNC

SELECT={
 NATIVE:'extract_code parse_test_pairs _normalize_stdout TIMEOUT_SECONDS',
 TRUNC:'truncate_test_code',
 APPS/'tf_skill_optimizer_appsplus.py':'_D5_FN_HARNESS_PRE _D5_TIMEOUT_PER_PAIR _d5_extract_sig _d5_coerce_arg _d5_build_call _evaluate_fn_call _evaluate_d5',
 APPS/'appsplus_eval_v2.py':'FNCALL_TIMEOUT_PER_PAIR _FN_PRELUDE _sig_from_source resolve_entry _to_runtime_elem _parse_expected _raw_out _run_pair _unwrap_expected_v2 _call_shapes evaluate_fncall _mk route_runtime evaluate_v2',
 APPS/'appsplus_contract_oracle.py':'',
}


def export(root,out):
    for path,names in SELECT.items():
        src=(root/path).read_text(); dest=out/path;dest.parent.mkdir(parents=True,exist_ok=True)
        if names:
            names=set(names.split()); seg=[]
            for node in ast.parse(src).body:
                if ((isinstance(node,ast.FunctionDef) and node.name in names) or
                    (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets))):
                    seg.append(ast.get_source_segment(src,node))
            dest.write_text('# Exact evaluator definitions extracted by export_fixture_sources.py; not a runnable optimizer.\n\n'+'\n\n'.join(seg)+'\n')
        else:
            dest.write_text(src)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();export(a.repo,a.out)
