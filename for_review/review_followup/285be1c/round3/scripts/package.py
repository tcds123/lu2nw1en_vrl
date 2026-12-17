#!/usr/bin/env python3
"""Build and verify the portable report archive. Never package raw repository data."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

REQUIRED='''report_round3.md README.md judging/multicase_semantics.md judging/fixture_results.json judging/contract_replay_summary.json judging/contract_records.jsonl judging/historical_impact.md skills/pro_s0.md skills/pro_step02.md skills/pro_step03.md skills/pro_step08.md skills/pro_step14.md skills/pro_step18.md skills/glm_step15.md skills/glm_step18.md skills/skill_diffs.md analysis/candidate_pairwise.json analysis/candidate_pairwise.md analysis/step3_vs_step8_cases.md analysis/rule_evidence.md design/minimal_algorithm.md design/experiment_proposal.md round2/report_round2.md'''.split()


def main(base,zpath):
    for rel in REQUIRED:
        assert (base/rel).is_file() and (base/rel).stat().st_size>0,rel
    paths=[p for p in sorted(base.rglob('*')) if p.is_file() and not p.is_symlink()
           and p.suffix in ('.md','.json','.jsonl','.py','.diff','.txt') and p.name!='manifest.json']
    entries={p.relative_to(base).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}
    src=base/'manifest.json'
    src.write_text(json.dumps({'round':3,'snapshot':'285be1cab67ef375591325609b35f72c047749ed',
        'data_scope':'historical Bolton Validation only; no Test rows or per-q Test caches',
        'new_model_api_calls':0,'training_run':False,'historical_outputs_modified':False,
        'stage5_jail_only':True,'files':entries},ensure_ascii=False,indent=2)+'\n')
    with ZipFile(zpath,'x',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for p in paths+[src]:z.write(p,arcname='round3/'+p.relative_to(base).as_posix())
    with ZipFile(zpath) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(entries)+1
        for name,meta in entries.items():
            assert hashlib.sha256(z.read('round3/'+name)).hexdigest()==meta['sha256'],name
    print(zpath,zpath.stat().st_size,hashlib.sha256(zpath.read_bytes()).hexdigest(),len(entries)+1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--zip',type=Path,required=True);a=p.parse_args();main(a.base,a.zip)
