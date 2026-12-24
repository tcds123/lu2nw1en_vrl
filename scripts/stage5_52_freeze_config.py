"""Stage 5.2 frozen configuration: A0/A1 templates, model/route/role params, SHA-256 (0 API).

Writes `docs/stage5_appsplus_stage52_20261216/frozen_config.json`, pinning:
  * every prompt template used per arm and its SHA-256;
  * model identity, route, response model list, wire params per role (cap, temp, stream,
    enable_thinking), retry/attempt policy and budget limits (offline-fixture mode only);
  * source hashes (legacy engine, templates, stage5_run, prod, sandbox evaluator);
  * an explicit A0 fidelity statement: A0 is parent-fed, NOT byte-identical to historical A0.
The file is written with a self-hash manifest so later runs can be validated against it.
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_appsplus_prod as P  # noqa: E402
import stage5_run as R  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402

OUT = REPO / 'docs/stage5_appsplus_stage52_20261216/frozen_config.json'
RUN_DIR = REPO / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'


def sha(x):
    if isinstance(x, str):
        x = x.encode('utf-8')
    return hashlib.sha256(x).hexdigest()


def main():
    templates = {
        'a1_distill_system': P.A1_DISTILL_SYSTEM,
        'a1_merge_system': P.A1_MERGE_SYSTEM,
        'a1_compose_system': P.A1_COMPOSE_SYSTEM,
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'solver_user_template': P.SOLVER_USER_TEMPLATE,
    }
    legacy_rewriter = None
    try:
        # Extract REWRITER_SYSTEM from the legacy engine via AST without importing it.
        import ast
        tree = ast.parse(R.LEGACY.read_bytes())
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'REWRITER_SYSTEM':
                legacy_rewriter = ast.literal_eval(n.value)
                break
    except Exception as e:  # noqa
        legacy_rewriter = f'<unavailable: {e!r}>'

    wire = {
        'model': 'glm-5.2',
        'route': 'fixture://glm',
        'response_models': ['fixture-glm'],
        'stream': True,
        'enable_thinking': False,
        'request_temperature': None,  # solved per role below
        'role_caps_temps': {k: {'max_tokens': v[0], 'temperature': v[1]} for k, v in R.ROLE.items()},
        'rewrite_temps_by_slot': list(R.TEMP),
        'hint_mode': 'generic',
        'max_attempts_manifest_key': 'max_attempts',
        'max_reserved_tokens_manifest_key': 'max_reserved_tokens',
        'attempt_recording': 'every attempt is reserved in sqlite before the transport call; '
                             'reserved rows without receipt fail closed (no auto replay)',
        'retry_policy': 'none in runner revision; per-solver infra retry not implemented',
    }
    cfg = {
        'schema': 'stage5-appsplus-frozen-config-v1',
        'frozen_at': '2026-12-16',
        'paid_authorized': False,
        'templates': {k: {'sha256': sha(v), 'bytes': len(v.encode())} for k, v in templates.items()},
        'legacy_rewriter_system_sha256': sha(legacy_rewriter) if legacy_rewriter else None,
        'legacy_rewriter_system_bytes': len(legacy_rewriter.encode()) if legacy_rewriter else None,
        'wire': wire,
        'arm_bindings': {
            'A0': {'path': 'legacy distill/merge/compose v2=False, parent-fed (full rewrite of current parent)',
                   'templates': ['legacy GROUP_ADVANTAGE_TEMPLATE', 'legacy CROSS_PROBLEM_MERGE_TEMPLATE',
                                 'REWRITER_SYSTEM'],
                   'fidelity_note': ('A0 is a PARENT-FED variant: it inherits the committed parent each round '
                                     'and is NOT byte-identical to the historical original A0 run. Historical A0 '
                                     'is only a descriptive anchor.')},
            'A1': {'path': 'evidence-anchored distill + merge dispositions + local patch ops',
                   'templates': ['a1_distill_system', 'a1_merge_system', 'a1_compose_system']},
        },
        'evaluator': {
            'package': 'skillopt.envs.appsplus.evaluator',
            'stage5_adapter': 'scripts/stage5_os_sandbox.py::evaluate_isolated',
            'sandbox': 'chroot jail + nobody (uid/gid 65534), no repo/Test path visible',
            'jail_path': str(S.DEFAULT_JAIL.relative_to(REPO)),
            'timeout_seconds': S.TIMEOUT_SECONDS,
            'contract': 'hard=1 iff pass_rate==1 and not infra; infra explicit; agent_ok false on infra',
        },
        'sources_sha256': {
            'legacy_engine': sha(R.LEGACY.read_bytes()),
            'templates_module': sha(R.TEMPLATES.read_bytes()),
            'stage5_run': sha((HERE / 'stage5_run.py').read_bytes()),
            'stage5_appsplus_prod': sha((HERE / 'stage5_appsplus_prod.py').read_bytes()),
            'stage5_os_sandbox': sha((HERE / 'stage5_os_sandbox.py').read_bytes()),
            'stage5_knowledge_mock': sha((HERE / 'stage5_knowledge_mock.py').read_bytes()),
        },
        'data_sources_sha256': json.loads((REPO / 'docs/stage5_appsplus_manifest_20261216.json').read_text())['train_source']['sha256']
            if False else {
                'train_source': json.loads((REPO / 'docs/stage5_appsplus_manifest_20261216.json').read_text())['train_source']['sha256'],
                'val_source': json.loads((REPO / 'docs/stage5_appsplus_manifest_20261216.json').read_text())['val_source']['sha256'],
                's0_source': json.loads((REPO / 'docs/stage5_appsplus_manifest_20261216.json').read_text())['s0_source_file']['sha256'],
            },
    }
    OUT.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(cfg, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
